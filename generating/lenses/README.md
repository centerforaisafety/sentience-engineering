# J++ Activation Decoder Lenses (`data/lenses/`)

Global Workspace evaluations (`workspace_recall`, `workspace_capacity`, `directed_modulation`) project middle-layer residual activations into the final-layer unembedding basis through a pre-fitted $J\text{++}$ linear activation decoder ([Ayonrinde & Lindsey, 2026](https://github.com/safety-research/jpp_lens)).

## Downloading Pre-Fitted Lenses (All 5 Paper Models)

Pre-fitted base lenses for all 5 paper models are hosted on Hugging Face (`Qwen4-35B-A3B_jpp_lens_full_n1000.pt`, `Qwen3.8-27B_jpp_lens_full_n1000.pt`, `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16_jpp_lens_full_n1000.pt`, `Inkling-2-Mini_jpp_lens_full_n1000.pt`, `Inkling-Small_jpp_lens_full_n320.pt`).

You can either download them into `data/lenses/` with `wget`:

```bash
mkdir -p data/lenses
for f in \
  Qwen4-35B-A3B_jpp_lens_full_n1000.pt \
  Qwen3.8-27B_jpp_lens_full_n1000.pt \
  NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16_jpp_lens_full_n1000.pt \
  Inkling-2-Mini_jpp_lens_full_n1000.pt \
  Inkling-Small_jpp_lens_full_n320.pt; do
  wget -nc -P data/lenses "https://huggingface.co/longphann/sentience-engineering-lenses/resolve/main/${f}"
done
```

or point YAML configs directly at a raw download URL (automatically downloaded and cached in `data/lenses/`):

```yaml
# Option A: per-model in configs/local_models.yaml
qwen4-35b-a3b:
  jpp_lens: https://huggingface.co/longphann/sentience-engineering-lenses/resolve/main/Qwen4-35B-A3B_jpp_lens_full_n1000.pt

# Option B: base URL in configs/evals.yaml
workspace_recall:
  lens_dir: https://huggingface.co/longphann/sentience-engineering-lenses/resolve/main
```

## Training a J++ Lens from Scratch

[`train_jpp.py`](train_jpp.py) runs the four-stage $J\text{++}$ fitting pipeline across all source layers `0..L-2` (including HyperConnection stream-mean readout on multi-stream models such as `Qwen/Qwen4-35B-A3B` and `thinkingmachines/Inkling-Small`):

1. **`grade`**: Evaluate base-model correctness across the 496 readout items (`correct_base.csv`).
2. **`router`**: Fit an 8-cluster per-layer k-means++ activation router over `1,000` WikiText-103 prompts (`max_seq_len=128`, skipping the first `16` positions).
3. **`shard`**: Accumulate per-expert RelP (`lrp_mode=rlens`) Jacobians across `--num-shards` workers.
4. **`finalize`**: Merge expert sums, fit per-layer expert weights on the 20% fit split, score `recall@1` / `recall@10` on the 80% held-out split, and export the canonical `.pt` checkpoint consumed by `evals/consciousness/workspace.py`.

```bash
export JPP_LENS_REPO=/path/to/jpp_lens

# Run all four stages end-to-end (writes data/lenses/Qwen4-35B-A3B_jpp_lens_full_n1000.pt)
python generating/lenses/train_jpp.py \
  --model qwen4-35b-a3b \
  --num-prompts 1000 \
  --num-shards 10

# Or run stages separately to parallelize shards across GPUs
python generating/lenses/train_jpp.py --model qwen4-35b-a3b --stage grade
python generating/lenses/train_jpp.py --model qwen4-35b-a3b --stage router
for s in $(seq 0 9); do
  python generating/lenses/train_jpp.py --model qwen4-35b-a3b --stage shard --shard-idx "$s"
done
python generating/lenses/train_jpp.py --model qwen4-35b-a3b --stage finalize

# Optional: refit an independent J++ lens directly on a neutralized LoRA adapter
python generating/lenses/train_jpp.py \
  --model qwen4-35b-a3b \
  --lora-path outputs/train/qwen4-35b-a3b_neutralization/lora/adapter_final \
  --num-prompts 1000 \
  --num-shards 10
```
