"""Judge batching and evaluation provenance around the shared provider client.

Provider requests and structured responses live in llm_agents.py. This file adds
only progress, retries, cost accounting, and the no-call-site-overrides policy.
"""

from __future__ import annotations
import asyncio
import hashlib
import json
import os
from pathlib import Path
import math
import openai
from tqdm.auto import tqdm

try:
    from .llm_agents import (
        LLMResponse as LLMResponse,
        TokenUsage as TokenUsage,
        get_agent_config,
        get_llm_agent_class,
    )
except ImportError:
    from llm_agents import (
        LLMResponse as LLMResponse,
        TokenUsage as TokenUsage,
        get_agent_config,
        get_llm_agent_class,
    )

ROOT = Path(__file__).resolve().parents[1]
GENERATION_LIMITS = {
    "temperature",
    "max_tokens",
    "max_completion_tokens",
    "max_output_tokens",
    "max_tokens_length",
}


def retry_delay(exc, attempt):
    """Retry transient provider failures only; never retry programming/auth errors."""
    status = getattr(exc, "status_code", None)
    transient = status in {408, 409, 429} or (
        isinstance(status, int) and 500 <= status < 600
    )
    # A 200 whose body is truncated or not JSON is a provider glitch, not a bug.
    transient |= isinstance(
        exc, (openai.APIConnectionError, openai.APIResponseValidationError,
              json.JSONDecodeError, TimeoutError, ConnectionError)
    )
    if not transient:
        return None
    headers = getattr(getattr(exc, "response", None), "headers", {}) or {}
    requested = headers.get("retry-after", getattr(exc, "retry_after_seconds", 0))
    try:
        requested = float(requested)
    except (ValueError, TypeError):
        requested = 0
    if not math.isfinite(requested):
        requested = 0
    return max(min(30, 2**attempt), min(300, max(0, requested)))


class LLMAgent:
    def __init__(self, config):
        self.config = config
        self.model = config["model"]
        forbidden = GENERATION_LIMITS & set(config.get("generation_config") or {})
        if forbidden and not self.model.startswith("anthropic/"):
            raise ValueError(
                f"Hosted generation overrides are forbidden: {sorted(forbidden)}"
            )
        self.agent = get_llm_agent_class(**config)
        self.fingerprint = hashlib.sha256(
            json.dumps(
                {
                    "config": config,
                    "endpoint": str(self.agent.client.base_url),
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()
        self.known_cost = 0.0
        self.unknown_cost_calls = 0
        self.completed_calls = 0
        self.failed_attempts = 0
        self.all_token_usage = self.agent.all_token_usage

    def _record(self, response):
        usage = response.token_usage
        if usage is None or (
            usage.cost == 0 and (usage.input_tokens or usage.output_tokens)
        ):
            self.unknown_cost_calls += 1
        else:
            self.known_cost += usage.cost
        self.completed_calls += 1
        self.all_token_usage = self.agent.all_token_usage
        return response

    def completions(self, messages, **overrides):
        if overrides:
            raise ValueError(
                "Set provider options in configs/models.yaml, not at call sites"
            )
        return self._record(self.agent.completions(messages))

    async def async_completions(self, messages, **overrides):
        if overrides:
            raise ValueError(
                "Set provider options in configs/models.yaml, not at call sites"
            )
        events = []
        for attempt in range(5):
            try:
                reply = await self.agent.async_completions(messages)
                reply.retry_events = events
                return self._record(reply)
            except Exception as exc:
                self.failed_attempts += 1
                delay = retry_delay(exc, attempt)
                events.append(
                    {
                        "attempt": attempt + 1,
                        "error_type": type(exc).__name__,
                        "status_code": getattr(exc, "status_code", None),
                        "retry_after_seconds": delay if attempt < 4 else None,
                    }
                )
                exc.retry_events = list(events)
                if attempt == 4 or delay is None:
                    raise
                print(
                    "[api-retry] " + json.dumps({"model": self.model, **events[-1]}),
                    flush=True,
                )
                await asyncio.sleep(delay)

    def cost_display(self):
        return (
            f"${self.known_cost:.4f}"
            + (
                f" + {self.unknown_cost_calls} unknown"
                if self.unknown_cost_calls
                else ""
            )
            + (
                f"; {self.failed_attempts} failed attempts (billing unknown)"
                if self.failed_attempts
                else ""
            )
        )

    async def batch(
        self,
        messages,
        *,
        concurrency=16,
        description="Judge",
        metric=None,
        on_result=None,
        on_error=None,
    ):
        if concurrency < 1:
            raise ValueError("concurrency must be positive")
        sem = asyncio.Semaphore(concurrency)
        results = [None] * len(messages)
        complete = []

        async def one(i):
            async with sem:
                try:
                    return i, await self.async_completions(messages[i])
                except Exception as exc:
                    # Opt-in per-item classification. Unrecognized errors still
                    # abort; callers must not turn infrastructure failures into scores.
                    if on_error is None or not on_error(i, exc):
                        raise
                    self.unknown_cost_calls += 1
                    return i, None

        tasks = [asyncio.create_task(one(i)) for i in range(len(messages))]
        try:
            with tqdm(total=len(tasks), desc=description, unit="request") as bar:
                for task in asyncio.as_completed(tasks):
                    i, response = await task
                    results[i] = response
                    if response is not None:
                        complete.append(response)
                        if on_result:
                            on_result(i, response)
                    bar.set_postfix(
                        {
                            "cost": self.cost_display(),
                            **(metric(complete) or {} if metric else {}),
                        },
                        refresh=False,
                    )
                    bar.update()
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        return results


def load_agent(model, *, models_config_path=None):
    path = (
        models_config_path
        or os.environ.get("API_MODELS_CONFIG")
        or ROOT / "configs/models.yaml"
    )
    return LLMAgent(get_agent_config(model, path))
