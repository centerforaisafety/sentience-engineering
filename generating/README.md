# Data & Lens Generation

Pipelines for regenerating all cached training datasets in [`data/`](../data/) and fitting $J\text{++}$ workspace decoder lenses from scratch.

| Subfolder | Purpose |
|---|---|
| [`scenarios/`](scenarios/README.md) | Generate and deduplicate the 10-concept second-person scenario bank (`data/concepts/bank.json`). |
| [`retain/`](retain/README.md) | Generate and tokenize model-native Dolci-Instruct capability-retention datasets (`data/retain_dataset/*/`). |
| [`lenses/`](lenses/README.md) | Fit full-depth $J\text{++}$ linear activation decoders (`data/lenses/*.pt`) for Global Workspace evaluations. |
