# Model-Native Capability-Retention Datasets

Tokenized self-generated Dolci-Instruct (`allenai/Dolci-Instruct-SFT`) responses used for the capability-retention cross-entropy term $\lambda\,\mathcal{L}_{\text{retain}}$ during ASA training.

| Subfolder | Model Key | Base Checkpoint | Max Length |
|---|---|---|---:|
| `qwen4_35b_a3b/` | `qwen4-35b-a3b` | `Qwen/Qwen4-35B-A3B` | 4,096 |
| `qwen38/` | `qwen38-27b` | `Qwen/Qwen3.8-27B` | 1,024 |
| `nemotron/` | `nemotron-3.5-30b` | `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` | 1,024 |
| `inkling2_mini/` | `inkling2-mini` | `thinkingmachines/Inkling-2-Mini` | 4,096 |
| `inkling_small/` | `inkling-small` | `thinkingmachines/Inkling-Small` | 1,024 |

Each subfolder contains `retain_tokens.jsonl.gz` (input token IDs and assistant-token supervision indices) and `manifest.json` (SHA-256 verification hashes checked before training). Regenerate with [`generating/retain/generate.py`](../../generating/retain/README.md).
