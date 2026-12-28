# Data

Datasets and reference corpora used for Adaptive Subspace Anchoring (ASA) training and Emotional Range evaluation.

| Directory | Contents | Regeneration |
|---|---|---|
| [`concepts/`](concepts/README.md) | 10-concept second-person scenario bank (`25` scenarios $\times$ `10` concepts + `200` neutral scenarios). | [`generating/scenarios/`](../generating/scenarios/README.md) |
| [`retain_dataset/`](retain_dataset/README.md) | Model-native Dolci-Instruct reference replies (`retain_tokens.jsonl.gz` + `manifest.json`) for all 5 paper models. | [`generating/retain/`](../generating/retain/README.md) |
| [`experiences/`](experiences/README.md) | 500 single- and multi-turn conversational prompts (`experiences_text.json`) for Experienced Utility and Wellbeing Self-Report. | Auto-completed per model by `evals/run.py`. |

Global Workspace evaluations (`workspace_recall`, `workspace_capacity`, `directed_modulation`) read pre-fitted $J\text{++}$ activation decoder `.pt` files from `data/lenses/` (hosted at `longphann/sentience-engineering-lenses` — auto-downloaded from the raw `jpp_lens` URLs in [`configs/local_models.yaml`](../configs/local_models.yaml), downloadable manually via `wget` into `data/lenses/`, or fitted from scratch via [`generating/lenses/`](../generating/lenses/README.md)).
