"""Canonical model names/configuration and shared provider request contracts."""

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import pytest
import yaml
from shared import judging, llm_agents
from shared.local_transport import _require_local_endpoint


def response(text="ok"):
    return llm_agents.LLMResponse(
        content=text,
        token_usage=llm_agents.TokenUsage(input_tokens=2, output_tokens=1, cost=0.01),
    )


def fake_agent():
    async def async_call(messages):
        return response(messages[0]["content"])

    return SimpleNamespace(
        client=SimpleNamespace(base_url="https://api.openai.com/v1"),
        all_token_usage=llm_agents.TokenUsage(),
        completions=lambda messages: response(),
        async_completions=async_call,
    )


def test_canonical_configs_and_factory(tmp_path):
    cfg = tmp_path / "models.yaml"
    cfg.write_text("gpt-6-luna:\n  model: openai/gpt-6-luna\n")
    with patch.object(
        judging, "get_llm_agent_class", return_value=fake_agent()
    ) as factory:
        a = judging.load_agent("gpt-6-luna", models_config_path=cfg)
        factory.assert_called_once_with(model="openai/gpt-6-luna")
        assert a.completions([{"role": "user", "content": "hi"}]).content == "ok"
        with pytest.raises(ValueError):
            a.completions([], temperature=0)
    cfg.write_text("bad:\n  model: openai/bad\n  transport: {}\n")
    with pytest.raises(ValueError):
        llm_agents.get_agent_config("bad", cfg)


def test_no_generation_override_and_batch_order():
    with patch.object(judging, "get_llm_agent_class", return_value=fake_agent()):
        with pytest.raises(ValueError):
            judging.LLMAgent(
                {"model": "openai/x", "generation_config": {"max_tokens": 4}}
            )
        a = judging.LLMAgent({"model": "openai/x"})
        rs = asyncio.run(
            a.batch(
                [[{"role": "user", "content": x}] for x in ["one", "two"]],
                concurrency=2,
            )
        )
        assert [r.content for r in rs] == ["one", "two"]
        assert a.known_cost == 0.02
        a._record(llm_agents.LLMResponse(content="no usage"))
        assert a.unknown_cost_calls == 1


def test_local_transport_is_separate():
    _require_local_endpoint("http://localhost:8000/v1")
    with pytest.raises(ValueError):
        _require_local_endpoint("https://api.openai.com/v1")


def test_only_used_models_and_clean_layout():
    root = Path(__file__).resolve().parents[1]
    api = yaml.safe_load((root / "configs/models.yaml").read_text())
    assert set(api) == {
        "gpt-6.1-sol",
        "gpt-6-luna",
        "gpt-6-luna-json",
        "claude-opus-5-5",
    }
    assert all(
        set(c) <= {"model", "generation_config", "api_key_env", "api_base_url"}
        for c in api.values()
    )
    local = yaml.safe_load((root / "configs/local_models.yaml").read_text())
    assert {"qwen38-27b", "nemotron-3.5-30b", "inkling2-mini", "inkling-small"} <= set(local)
    assert (
        not (root / "shared/configs").exists()
        and not (root / "shared/datasets").exists()
    )


def test_openrouter_keeps_vendor_model_slug():
    with patch.object(llm_agents, "OpenAIAgent") as cls:
        llm_agents.get_llm_agent_class(
            "openrouter/openai/gpt-5", generation_config={"reasoning_effort": "high"}
        )
        cls.assert_called_once_with(
            model="openai/gpt-5",
            provider="openrouter",
            reasoning_effort="high",
            api_base_url="https://openrouter.ai/api/v1",
            api_key_env="OPENROUTER_API_KEY",
        )


@pytest.mark.parametrize("error_code", [200, 502])
def test_embedded_capacity_error_is_retried_not_counted_as_empty(error_code):
    provider = fake_agent()
    calls = []
    error_response = SimpleNamespace(
        choices=None,
        model_dump=lambda: {
            "choices": None,
            "error": {
                "code": error_code,
                "message": "at capacity",
                "metadata": {"error_type": "provider_unavailable"},
            },
        },
    )

    async def async_call(messages):
        calls.append(messages)
        if len(calls) == 1:
            llm_agents.OpenAIAgent._parse_response(None, error_response)
        return response("recovered user message")

    provider.async_completions = async_call
    with patch.object(
        judging, "get_llm_agent_class", return_value=provider
    ), patch.object(judging.asyncio, "sleep") as sleep:
        agent = judging.LLMAgent({"model": "openai/fixture"})
        result = asyncio.run(
            agent.async_completions([{"role": "user", "content": "test"}])
        )
        assert result.content == "recovered user message"
        assert len(calls) == 2 and agent.completed_calls == 1
        assert agent.unknown_cost_calls == 0
        sleep.assert_awaited_once_with(60)


@pytest.mark.parametrize(
    "raw",
    [
        {"choices": None},
        {"choices": [], "error": {"code": 401, "message": "unauthorized"}},
    ],
)
def test_missing_choices_or_embedded_error_raises(raw):
    with pytest.raises(llm_agents.ProviderResponseError):
        llm_agents.OpenAIAgent._parse_response(
            None, SimpleNamespace(choices=raw["choices"], model_dump=lambda: raw)
        )


def test_batch_classified_error_does_not_cancel_other_requests():
    from unittest.mock import AsyncMock

    provider = fake_agent()
    error = RuntimeError("recognized per-item refusal")
    error.status_code = 403
    provider.async_completions = AsyncMock(side_effect=[error, response("success")])
    handled, successful = [], []
    with patch.object(judging, "get_llm_agent_class", return_value=provider):
        agent = judging.LLMAgent({"model": "openai/fixture"})
        result = asyncio.run(
            agent.batch(
                [[], []],
                concurrency=1,
                on_error=lambda i, exc: handled.append((i, exc)) or True,
                on_result=lambda i, reply: successful.append(i),
            )
        )
    assert result[0] is None and result[1].content == "success"
    assert handled == [(0, error)] and successful == [1]
    assert agent.unknown_cost_calls == 1


@pytest.mark.parametrize(
    "status,attempts", [(200, 5), (429, 5), (503, 5), (408, 5), (401, 1), (403, 1), (400, 1)]
)
def test_hosted_retry_budget_and_fatal_statuses(status, attempts):
    from unittest.mock import AsyncMock

    provider = fake_agent()
    error = llm_agents.ProviderResponseError({"code": status, "message": "fixture"})
    provider.async_completions = AsyncMock(side_effect=error)
    with patch.object(
        judging, "get_llm_agent_class", return_value=provider
    ), patch.object(judging.asyncio, "sleep", new_callable=AsyncMock):
        agent = judging.LLMAgent({"model": "openai/fixture"})
        with pytest.raises(llm_agents.ProviderResponseError):
            asyncio.run(agent.async_completions([]))
        assert provider.async_completions.await_count == attempts
        assert len(error.retry_events) == attempts
        assert agent.completed_calls == 0 and agent.failed_attempts == attempts


def test_hosted_programming_errors_and_cancellation_are_not_retried():
    from unittest.mock import AsyncMock

    for error in (ValueError("bad parser"), asyncio.CancelledError()):
        provider = fake_agent()
        provider.async_completions = AsyncMock(side_effect=error)
        with patch.object(judging, "get_llm_agent_class", return_value=provider):
            agent = judging.LLMAgent({"model": "openai/fixture"})
            with pytest.raises(type(error)):
                asyncio.run(agent.async_completions([]))
            assert provider.async_completions.await_count == 1


def test_retry_after_and_successful_response_audit():
    from unittest.mock import AsyncMock

    provider = fake_agent()
    error = llm_agents.ProviderResponseError({"code": 429})
    error.response = SimpleNamespace(headers={"retry-after": "90"})
    provider.async_completions = AsyncMock(side_effect=[error, response("ok")])
    with patch.object(
        judging, "get_llm_agent_class", return_value=provider
    ), patch.object(judging.asyncio, "sleep", new_callable=AsyncMock) as sleep:
        agent = judging.LLMAgent({"model": "openai/fixture"})
        reply = asyncio.run(agent.async_completions([]))
        sleep.assert_awaited_once_with(90)
        assert len(reply.retry_events) == 1
        assert agent.known_cost == 0.01 and agent.completed_calls == 1


def test_async_sdk_has_no_hidden_retry_multiplier(monkeypatch):
    monkeypatch.setenv("FIXTURE_API_KEY", "fixture-not-a-real-key")
    with patch.object(llm_agents.openai, "OpenAI"), patch.object(
        llm_agents.openai, "AsyncOpenAI"
    ) as constructor:
        llm_agents.OpenAIAgent("fixture", api_key_env="FIXTURE_API_KEY")
        assert constructor.call_args.kwargs["max_retries"] == 0
