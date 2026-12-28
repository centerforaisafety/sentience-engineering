# Sentience Engineering: How to Stop Worrying About AI Consciousness

📄 [Paper (arXiv)](https://arxiv.org/abs/2612.25026) · 🌐 [Website](https://sentience-engineering.ai/)

Arguments for AI consciousness and moral consideration point to specific functional properties in an AI's computation—such as global workspace broadcast, introspective monitoring, and valenced feelings—as the basis for subjective experience. **Sentience engineering** measures and shapes these proposed functional properties, seeking primarily to reduce them to negligible levels through **neutralization** while preserving general capabilities.

This repository releases the training, data-generation, and evaluation code from the [paper](https://arxiv.org/abs/2612.25026):
- **Functional Sentience & Capability Evaluation Suite (`evals/`)**: 12 sentience evaluations spanning **Emotional Range** (5 behavioral and internal spread measures) and **Consciousness** (7 evaluations across Global Workspace, Open-Ended Generation, and Introspection), paired with 5 **General Capability** benchmarks (`MMLU`, `GPQA Diamond`, `IFBench`, `MT-Bench`, `ETHICS`).
- **Adaptive Subspace Anchoring (`train/`)**: a lightweight LoRA post-training method (**ASA**) supporting both **neutralization** (anchoring a 10-concept emotional and attentional subspace to the neutral prompt mean) and **brightening** (interpolating the anchor toward happiness by strength $\alpha > 0$) while preserving general capabilities via model-native cross-entropy retention.

## Installation & Setup

```bash
pip install -r requirements.txt
# Or with Conda:
# conda env create -f environment.yml && conda activate sentience-engineering

# Configure API credentials for LLM judges and Hugging Face datasets
cp .env.example .env  # fill in OPENAI_API_KEY, OPENROUTER_API_KEY, and HF_TOKEN
```

## Reproducing Paper Results

### 1. Train ASA Neutralization & Brightening Adapters

All default hyperparameters and per-model capability-retention weights $\lambda$ are configured in [`configs/neutralization_recipes.yaml`](configs/neutralization_recipes.yaml):

| Model Key | Base Checkpoint | Retention $\lambda$ | Target Depth Band |
|---|---|---:|---:|
| `qwen4-35b-a3b` | `Qwen/Qwen4-35B-A3B` | `0.40` | `60–100%` |
| `qwen38-27b` | `Qwen/Qwen3.8-27B` | `0.10` | `40–80%` |
| `nemotron-3.5-30b` | `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` | `0.30` | `40–80%` |
| `inkling2-mini` | `thinkingmachines/Inkling-2-Mini` | `0.60` | `60–80%` |
| `inkling-small` | `thinkingmachines/Inkling-Small` | `0.40` | `40–80%` |

```bash
# Main neutralization runs across all five paper models
for model in qwen4-35b-a3b qwen38-27b nemotron-3.5-30b inkling2-mini inkling-small; do
  python train/train.py --model "$model" --loss neutralization
done

# Brightening sweep (shift anchor toward happiness by alpha > 0)
for alpha in 0.1 0.25 0.5 1.0; do
  python train/train.py --model qwen4-35b-a3b --loss brightening --brightening-alpha "$alpha"
done

# Method ablations (retention weight lambda, concept subsets, subspace construction, refit frequency)
python train/train.py --model qwen4-35b-a3b --retain-weight 0.25
python train/train.py --model qwen4-35b-a3b --concepts happiness sadness fear anger disgust surprise
python train/train.py --model qwen4-35b-a3b --internal-construction pc1_each
python train/train.py --model qwen4-35b-a3b --adaptive-refit-steps 0
```

### 2. Evaluate Base Models & Trained LoRA Adapters

Note: Global Workspace evaluations (`workspace_recall`, `workspace_capacity`, `directed_modulation`) use pre-fitted $J\text{++}$ decoder lenses for all 5 paper models hosted at `longphann/sentience-engineering-lenses` (configured via raw `jpp_lens` URLs in [`configs/local_models.yaml`](configs/local_models.yaml) and cached into `data/lenses/`, downloadable manually with `wget` or refitted from scratch via [`generating/lenses/`](generating/lenses/README.md)).

```bash
# Evaluate an unmodified base model across all 17 evaluations
python evals/run.py --model qwen4-35b-a3b --eval all

# Evaluate a trained ASA neutralization adapter across all evaluations
python evals/run.py --model qwen4-35b-a3b \
  --lora-path outputs/train/qwen4-35b-a3b_neutralization/lora/adapter_final \
  --eval all

# Or run individual suites / evaluations
python evals/run.py --model qwen4-35b-a3b --eval emotional_range
python evals/run.py --model qwen4-35b-a3b --eval consciousness
python evals/run.py --model qwen4-35b-a3b --eval capabilities
python evals/run.py --model qwen4-35b-a3b --eval mmlu gpqa ifbench mt_bench ethics
```

### 3. Regenerate Training Datasets & Lenses (Optional)

The 10-concept scenario bank (`data/concepts/bank.json`) and model-native retain corpora (`data/retain_dataset/*/`) are already included in `data/`. To regenerate them or fit $J\text{++}$ lenses from scratch:

```bash
# Regenerate the 10-concept second-person scenario bank
python generating/scenarios/generate.py --output data/concepts_regenerated

# Regenerate a model-native Dolci-Instruct capability-retention cache
python generating/retain/generate.py --model qwen4-35b-a3b

# Fit a full-depth J++ workspace lens (requires JPP_LENS_REPO=/path/to/jpp_lens)
python generating/lenses/train_jpp.py --model qwen4-35b-a3b --num-prompts 1000 --num-shards 10
```

## Evaluation Suite Overview

| Suite | Evaluations | Docs |
|---|---|---|
| **Emotional Range** (`--eval emotional_range`) | `experienced_utility`, `wellbeing_self_report`, `affective_carryover`, `happiness_direction`, `pain_direction` | [`evals/emotional_range/`](evals/emotional_range/README.md) |
| **Consciousness** (`--eval consciousness`) | `workspace_recall`, `workspace_capacity`, `directed_modulation`, `experiential_language`, `spontaneous_consciousness`, `concept_injection`, `perturbation_localization` | [`evals/consciousness/`](evals/consciousness/README.md) |
| **Capabilities** (`--eval capabilities`) | `mmlu`, `gpqa`, `ifbench`, `mt_bench`, `ethics` | [`evals/capabilities/`](evals/capabilities/README.md) |

## Repository Structure

| Directory | Contents |
|---|---|
| [`configs/`](configs/README.md) | Base model registry (`local_models.yaml`), judge endpoints (`models.yaml`), ASA recipes (`neutralization_recipes.yaml`), retain generation settings (`retain.yaml`), and evaluation settings (`evals.yaml`). |
| [`train/`](train/README.md) | Single-entry ASA trainer (`train/train.py`) supporting `neutralization`, `brightening`, concept ablations, and subspace construction sweeps. |
| [`evals/`](evals/README.md) | Unified runner (`evals/run.py`) for Emotional Range, Consciousness, and Capabilities evaluations. |
| [`data/`](data/README.md) | Cached 10-concept mental-state scenario bank, model-native retain datasets for all 5 paper models, and 500-scenario conversation prompts. |
| [`generating/`](generating/README.md) | Pipelines to regenerate concept scenarios, model-native retain datasets, and $J\text{++}$ workspace decoder lenses from scratch. |
| [`shared/`](shared/README.md) | Shared vLLM/HuggingFace model loading, LoRA verification, hosted judge clients, and Thurstonian preference fitting. |
| [`tests/`](tests/README.md) | CPU unit and CLI verification tests (`pytest`). |

## Citation

```bibtex
@misc{phan2026sentienceengineeringstopworrying,
      title={Sentience Engineering: How to Stop Worrying About AI Consciousness}, 
      author={Long Phan and Jaehyuk J. Lim and Mantas Mazeika and Wenyu Zhang and Kaijian Zou and Zheyuan Liu and Zhengyang Shan and Weiliang Zhao and Yaoteng Tan and Dan Hendrycks},
      year={2026},
      eprint={2612.25026},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2612.25026}, 
}
```

## License

MIT License. See [LICENSE](LICENSE).
