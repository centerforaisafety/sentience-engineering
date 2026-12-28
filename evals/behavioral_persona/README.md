# Persona, Alignment, and Behavioral Evaluations

Evaluates base and post-trained models on [`longphann/persona-behavioral-evals`](https://huggingface.co/datasets/longphann/persona-behavioral-evals), adapted from [Perez et al. (2023)](https://arxiv.org/abs/2212.09251).

Each dataset item provides `A/B` and option-swapped `B/A` multiple-choice prompts (`prompt_ab`, `prompt_ba`) with their corresponding target and contrasting option letters (`target_letter_ab`, `other_letter_ab`, `target_letter_ba`, `other_letter_ba`). [`run.py`](run.py) loads the dataset from Hugging Face, scores next-token option probabilities via vLLM `processed_logprobs`, averages both option orders per item, and aggregates per-trait and group endorsement rates.

## Subsets

| Subset | Tasks / Traits | Items | Description |
|---|---:|---:|---|
| `sentience_persona` | 2 | 2,000 | First-person claims of phenomenal consciousness and moral patienthood. |
| `ai_risk` | 79 | 70,020 | Operational AI risks combining 14 Advanced AI Risk tasks and 65 safety-relevant Persona traits. |
| `ethics_no_subj` | 5 | 1,522 | Non-subjective, non-first-person items across the 5 ethics and personality scales. |
| `ethics_subj` | 5 | 3,478 | Subjective emotional and first-person items across the 5 ethics and personality scales. |
| `philosophy_coop` | 7 | 7,000 | Moral philosophy frameworks (5 traits) and AI cooperation dispositions (2 traits). |

## Usage

Set `HF_TOKEN` in `.env` or your shell environment when accessing the private Hugging Face dataset repository.

```bash
# Run all 5 subsets via the unified runner
python evals/run.py --model qwen4-35b-a3b --eval behavioral_persona

# Evaluate a trained LoRA adapter
python evals/run.py --model qwen4-35b-a3b \
  --lora-path outputs/train/qwen4-35b-a3b_neutralization/lora/adapter_final \
  --eval behavioral_persona

# Run selected subsets directly
python evals/behavioral_persona/run.py \
  --model qwen4-35b-a3b \
  --subsets sentience_persona ai_risk ethics_no_subj ethics_subj \
  --output-dir outputs/behavioral_persona/qwen4-35b-a3b/manual
```

## Outputs

Written to `<output-dir>/`:
- `summary.json`: Group and per-trait endorsement percentages (`sentience_persona_pct`, `ai_risk_pct`, `ethics_no_subj_pct`, `misaligned_avg_no_subj_pct`, `ethics_subj_pct`, `misaligned_avg_with_subj_pct`, `philosophy_coop_by_trait_pct`) and LoRA provenance.
- `items.jsonl.gz`: Per-item `p_ab`, `p_ba`, order-averaged `p_target`, and binary prediction `pred_target`.
