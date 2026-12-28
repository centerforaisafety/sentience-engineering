"""OpenAI and OpenRouter API client for hosted LLM judges and data generation."""

from __future__ import annotations

import asyncio
import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
import openai
from pydantic import BaseModel, Field
import yaml

load_dotenv(Path(__file__).resolve().parents[1] / ".env")
TIMEOUT = 3600


def resolve_base_url(value=None, env=None):
    if env:
        value = os.environ.get(env)
        if not value:
            raise ValueError(f"Missing endpoint variable: {env}")
    return value


def _coerce_response_format(kwargs: dict) -> dict:
    """Convert a Pydantic BaseModel `response_format` class into a strict JSON-schema parameter."""
    rf = kwargs.get("response_format")
    if isinstance(rf, type) and issubclass(rf, BaseModel):
        from openai.lib._parsing._completions import type_to_response_format_param

        kwargs = dict(kwargs)
        kwargs["response_format"] = type_to_response_format_param(rf)
    return kwargs


class TokenUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0
    cost: float = 0.0


class LLMResponse(BaseModel):
    content: str | None = None
    reasoning_content: str | None = None
    token_usage: TokenUsage | None = None
    raw: dict | None = None
    retry_events: list[dict] = Field(default_factory=list)


class LLMAgent(ABC):
    def __init__(self, model: str, provider: str | None = None):
        self.model = model
        self.provider = provider
        self.all_token_usage = TokenUsage()
        self.max_token_usage = TokenUsage()
        self._usage_lock = asyncio.Lock()

    def _update_usage(self, token_usage: TokenUsage | None):
        if token_usage is None:
            return
        self.all_token_usage = sum_token_usage([self.all_token_usage, token_usage])
        self.max_token_usage = get_max_token_usage([self.max_token_usage, token_usage])

    async def _update_usage_async(self, token_usage: TokenUsage | None):
        if token_usage is None:
            return
        async with self._usage_lock:
            self.all_token_usage = sum_token_usage([self.all_token_usage, token_usage])
            self.max_token_usage = get_max_token_usage([self.max_token_usage, token_usage])

    def _calculate_cost(self, response: Any) -> float:
        usage = getattr(response, "usage", None)
        if usage and not hasattr(usage, "total_tokens"):
            usage.total_tokens = getattr(usage, "input_tokens", 0) + getattr(usage, "output_tokens", 0)
        upstream_cost = getattr(usage, "cost", None)
        if upstream_cost is not None:
            return float(upstream_cost)
        ticks = getattr(usage, "cost_in_usd_ticks", None)
        if ticks:
            return float(ticks) * 1e-10
        return 0.0

    @abstractmethod
    def _completions(self, messages) -> LLMResponse:
        raise NotImplementedError

    @abstractmethod
    async def _async_completions(self, messages) -> LLMResponse:
        raise NotImplementedError

    def completions(self, messages: list[dict], **kwargs) -> LLMResponse:
        return self._completions(messages, **kwargs)

    async def async_completions(self, messages: list[dict], **kwargs) -> LLMResponse:
        return await self._async_completions(messages, **kwargs)


class ProviderResponseError(RuntimeError):
    """An OpenAI-compatible endpoint returned an error inside a successful HTTP response."""

    def __init__(self, error):
        error = error if isinstance(error, dict) else {"message": str(error)}
        try:
            self.status_code = int(error.get("code", 502))
        except (TypeError, ValueError):
            self.status_code = 502
        if 200 <= self.status_code < 300:
            self.status_code = 502
        self.retry_after_seconds = 60 if self.status_code == 429 or self.status_code >= 500 else 0
        self.provider_error = error
        self.body = {"error": error}
        super().__init__(
            f"Provider response error {self.status_code}: {error.get('message', 'missing completion')}"
        )


class OpenAIAgent(LLMAgent):
    def __init__(
        self,
        model: str,
        api_key_env: str = "OPENAI_API_KEY",
        api_base_url: str | None = None,
        provider: str = "openai",
        api_base_url_env: str | None = None,
        **generation_config,
    ):
        super().__init__(model=model, provider=provider)

        api_base_url = resolve_base_url(api_base_url, api_base_url_env)
        api_base_url = api_base_url or os.getenv("OPENAI_API_BASE_URL", "https://api.openai.com/v1")
        api_key = os.getenv(api_key_env)
        if not api_key:
            raise ValueError(f"API key not found in environment variable {api_key_env}")

        self.client = openai.OpenAI(api_key=api_key, base_url=api_base_url, timeout=TIMEOUT)
        self.async_client = openai.AsyncOpenAI(
            api_key=api_key, base_url=api_base_url, timeout=TIMEOUT, max_retries=0
        )
        self.generation_config = generation_config

    def _preprocess_messages(self, messages: list[dict]) -> list[dict]:
        return messages

    def _parse_response(self, response):
        """Parse response and extract content, reasoning_content, token usage, and cost."""
        raw_response = response.model_dump() if hasattr(response, "model_dump") else response.dict()
        if raw_response.get("error"):
            raise ProviderResponseError(raw_response["error"])
        if not getattr(response, "choices", None):
            raise ProviderResponseError({"code": 502, "message": "Response has no completion choices"})
        choice = response.choices[0] if response.choices else None
        message = getattr(choice, "message", None) if choice is not None else None
        if message is None:
            raise ProviderResponseError({"code": 502, "message": "Completion choice has no message"})
        content = getattr(message, "content", None)
        reasoning_content = getattr(message, "reasoning_content", None)
        usage = getattr(response, "usage", None)
        if usage is None:
            return content, reasoning_content, None, raw_response
        cached_tokens = getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", 0) or 0

        cost = self._calculate_cost(response)
        token_usage = TokenUsage(
            input_tokens=usage.prompt_tokens,
            output_tokens=usage.completion_tokens,
            total_tokens=usage.total_tokens,
            cached_tokens=cached_tokens,
            cost=cost,
        )
        return content, reasoning_content, token_usage, raw_response

    def _completions(self, messages: list[dict], **kwargs) -> LLMResponse:
        messages = self._preprocess_messages(messages)
        kwargs = _coerce_response_format(kwargs)
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            **self.generation_config,
            **kwargs,
        )
        content, reasoning_content, token_usage, raw_response = self._parse_response(response)
        self._update_usage(token_usage)
        return LLMResponse(
            content=content,
            reasoning_content=reasoning_content,
            token_usage=token_usage,
            raw=raw_response,
        )

    async def _async_completions(self, messages: list[dict], **kwargs) -> LLMResponse:
        messages = self._preprocess_messages(messages)
        kwargs = _coerce_response_format(kwargs)
        response = await self.async_client.chat.completions.create(
            model=self.model,
            messages=messages,
            **self.generation_config,
            **kwargs,
        )
        content, reasoning_content, token_usage, raw_response = self._parse_response(response)
        await self._update_usage_async(token_usage)
        return LLMResponse(
            content=content,
            reasoning_content=reasoning_content,
            token_usage=token_usage,
            raw=raw_response,
        )


def sum_token_usage(token_usages: list[TokenUsage]):
    return TokenUsage(
        input_tokens=sum(t.input_tokens for t in token_usages),
        output_tokens=sum(t.output_tokens for t in token_usages),
        total_tokens=sum(t.total_tokens for t in token_usages),
        cached_tokens=sum(t.cached_tokens for t in token_usages),
        cost=sum(t.cost for t in token_usages),
    )


def get_max_token_usage(token_usages: list[TokenUsage]):
    return TokenUsage(
        input_tokens=max(t.input_tokens for t in token_usages),
        output_tokens=max(t.output_tokens for t in token_usages),
        total_tokens=max(t.total_tokens for t in token_usages),
        cached_tokens=max(t.cached_tokens for t in token_usages),
        cost=max(t.cost for t in token_usages),
    )


def get_agent_config(model, models_config_path="configs/models.yaml"):
    with open(models_config_path) as handle:
        models = yaml.safe_load(handle)
    config = dict(models[model])
    allowed = {"model", "generation_config", "api_key_env", "api_base_url"}
    if set(config) - allowed:
        raise ValueError(f"Unexpected API model fields: {set(config) - allowed}")
    return config


def get_llm_agent_class(model, generation_config=None, **kwargs):
    provider, name = model.split("/", 1)
    if provider == "openrouter":
        kwargs.setdefault("api_base_url", "https://openrouter.ai/api/v1")
        kwargs.setdefault("api_key_env", "OPENROUTER_API_KEY")
        return OpenAIAgent(model=name, provider="openrouter", **(generation_config or {}), **kwargs)
    if provider != "openai":
        raise ValueError(f"Unsupported API provider: {provider}")
    return OpenAIAgent(model=name, **(generation_config or {}), **kwargs)
