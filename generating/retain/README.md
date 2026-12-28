# Capability-Retention Dataset Generation

Generates model-native self-distillation datasets (`retain_tokens.jsonl.gz` + `manifest.json`) from `allenai/Dolci-Instruct-SFT` using the per-model settings in [`../../configs/retain.yaml`](../../configs/retain.yaml).

- [`plan.py`](plan.py): Deterministic prompt pool selection and training draw-index verification.
- [`generate.py`](generate.py): Runs vLLM generation with the unmodified base model, applies sequence-length and EOS overflow filtering, records assistant-token supervision spans, and writes SHA-256 provenance manifests.

```bash
# Preview resolved retain generation settings without loading GPUs
python generating/retain/generate.py --model qwen4-35b-a3b --dry-run

# Regenerate a model's retain cache
python generating/retain/generate.py --model qwen4-35b-a3b
```
