# Shared Runtime & Utilities

Shared model loading, LoRA verification, hosted API judge clients, and preference-fitting modules used across `train/`, `generating/`, and `evals/`.

| Path | Description |
|---|---|
| [`llm_agents.py`](llm_agents.py) & [`judging.py`](judging.py) | OpenAI and OpenRouter async batch clients with retry handling and response caching for LLM judges. |
| [`local_transport.py`](local_transport.py) | Local/private HTTP transport client for local vLLM servers. |
| [`jsonl_cache.py`](jsonl_cache.py) | Append-only JSONL disk cache for resumable evaluation stages. |
| [`utils/`](utils/README.md) | vLLM and HuggingFace engine loaders, LoRA adapter verification, chat-template helpers, and run-directory layout. |
| [`utility/`](utility/README.md) | Pairwise comparison graph construction and Gaussian Thurstonian utility fitting for Experienced Utility. |
