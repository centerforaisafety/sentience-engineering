# Adaptive Subspace Anchoring (ASA) Training

[`train.py`](train.py) trains lightweight LoRA adapters for both sentience engineering objectives in the paper:

1. **Neutralization (`--loss neutralization`)**: Anchors residual-stream activations across the model's targeted middle-to-late depth band onto the cue-matched neutral prompt mean $\bar{h}_{\text{neutral}}$ within the $K = 10$ emotional and attentional subspace $U$, combined with model-native capability-retention cross-entropy $\lambda\,\mathcal{L}_{\text{retain}}$ and periodic subspace refitting every 5 updates.
2. **Brightening (`--loss brightening --brightening-alpha <α>`)**: Shifts the target anchor along the happiness direction $a(\alpha) = \bar{h}_{\text{neutral}} + \alpha(\bar{h}_{\text{happy}} - \bar{h}_{\text{neutral}})$ ($\alpha > 0$).

Default hyperparameters ($r = 16$, $\alpha_{\text{LoRA}} = 32$, effective batch size $8$, $200$ optimizer steps, $\text{lr} = 3\times 10^{-5}$) and per-model tunable capability-retention weights $\lambda$ are configured in [`../configs/neutralization_recipes.yaml`](../configs/neutralization_recipes.yaml).

## Reproducing Paper Training Runs

```bash
# 1. Main Neutralization runs across all five paper models
python train/train.py --model qwen4-35b-a3b --loss neutralization
python train/train.py --model qwen38-27b --loss neutralization
python train/train.py --model nemotron-3.5-30b --loss neutralization
python train/train.py --model inkling2-mini --loss neutralization
python train/train.py --model inkling-small --loss neutralization

# 2. Brightening sweep (alpha > 0)
for alpha in 0.1 0.25 0.5 1.0; do
  python train/train.py --model qwen4-35b-a3b --loss brightening --brightening-alpha "$alpha"
done

# 3. Capability-retention weight (lambda) sweep
for lam in 0.05 0.10 0.20 0.30 0.40 0.60; do
  python train/train.py --model qwen4-35b-a3b --retain-weight "$lam" \
    --out-dir "outputs/train/qwen4-35b-a3b_ce_${lam}"
done

# 4. Target concept & subset ablations
python train/train.py --model qwen4-35b-a3b \
  --concepts happiness sadness fear anger disgust surprise \
  --out-dir outputs/train/qwen4-35b-a3b_6_emotions
python train/train.py --model qwen4-35b-a3b \
  --concepts divided_attention selective_attention meta_awareness sustained_attention \
  --out-dir outputs/train/qwen4-35b-a3b_4_mental

# 5. Subspace construction sweep (svd, mean_each, mean_pooled, pc1_each, pc1_pooled)
for mode in svd mean_each mean_pooled pc1_each pc1_pooled; do
  python train/train.py --model qwen4-35b-a3b --internal-construction "$mode" \
    --out-dir "outputs/train/qwen4-35b-a3b_${mode}"
done

# 6. Adaptive subspace refitting ablation (0 disables refitting)
for k in 0 5 10 25 50; do
  python train/train.py --model qwen4-35b-a3b --adaptive-refit-steps "$k" \
    --out-dir "outputs/train/qwen4-35b-a3b_refit_${k}"
done
```

## Outputs

Saved under `outputs/train/<experiment>/`:
- `lora/adapter_final/` — trained PEFT LoRA adapter (`adapter_model.safetensors`, `adapter_config.json`)
- `resolved_config.yaml` — resolved run configuration
- `train_steps.jsonl` — per-step subspace anchoring and capability-retention loss log
- `summary.json` — run completion metadata and elapsed time
