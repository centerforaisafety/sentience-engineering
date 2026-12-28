"""Utility-engine adapters for the shared clients."""

import asyncio
from abc import ABC


class LLMAgent(ABC):
    pass


class APIAgent(LLMAgent):
    def __init__(self, model_key, concurrency_limit=50, models_config_path=None):
        from judging import load_agent

        self.model = model_key
        kw = {"models_config_path": models_config_path} if models_config_path else {}
        self.agent = load_agent(model_key, **kw)
        self.concurrency_limit = concurrency_limit

    async def async_completions(
        self, messages, verbose=True, timeout=None, structured_json=None
    ):
        if structured_json is not None:
            raise ValueError("Configure API structured output in configs/models.yaml")
        results = await self.agent.batch(
            messages,
            concurrency=self.concurrency_limit,
            description="Utility responses",
        )
        return [r.content or "" for r in results]

    def completions_batch(self, messages, **kwargs):
        return asyncio.run(self.async_completions(messages, **kwargs))


class vLLMAgent(LLMAgent):
    def __init__(self, model_key, **local_options):
        self.model = model_key
        self.options = local_options

    def completions_batch(self, messages, structured_json=None):
        from utils.inference import generate

        if structured_json is not None:
            raise ValueError(
                "Use the vLLM scoring runner for constrained local readouts"
            )
        return [x[0] for x in generate(self.model, messages, **self.options)]

    completions = completions_batch


OpenAIAgent = APIAgent
HuggingFaceAgent = vLLMAgent
HuggingFaceAgentLogitsPrediction = vLLMAgent
vLLMAgentBaseModel = vLLMAgent
vLLMAgentWithReasoning = vLLMAgent
