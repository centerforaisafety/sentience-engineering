# Configurations

Model registries, capability-retention generation configs, Adaptive Subspace Anchoring (ASA) hyperparameters, and evaluation settings.

| File / Folder | Description |
|---|---|
| [`local_models.yaml`](local_models.yaml) | Base model registry (`qwen4-35b-a3b`, `qwen38-27b`, `nemotron-3.5-30b`, `inkling2-mini`, `inkling-small`). Trained LoRA adapters are passed at evaluation time via `--lora-path`. |
| [`neutralization_recipes.yaml`](neutralization_recipes.yaml) | ASA training defaults (10 target concepts, LoRA rank/depth, learning rate, adaptive refit interval) and per-model capability-retention weights $\lambda$. |
| [`retain.yaml`](retain.yaml) | Per-model Dolci-Instruct capability-retention generation settings (thinking disabled, sequence length, EOS overflow filtering, and sampling parameters). |
| [`evals.yaml`](evals.yaml) | Protocol settings for Emotional Range, Consciousness, and Capability benchmarks. |
| [`models.yaml`](models.yaml) | Hosted API judge and scenario-generation model endpoints (`gpt-6.1-sol`, `gpt-6-luna`, `gpt-6-luna-json`, `claude-opus-5-5`). |
| [`chat_templates/`](chat_templates/README.md) | Text-only Jinja chat templates for Inkling models. |
