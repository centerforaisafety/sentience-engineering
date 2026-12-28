# MMLU

Zero-shot 57-subject MMLU evaluation ($14{,}042$ test questions from `cais/mmlu`) scored via exact `A/B/C/D` next-token choice log probabilities with live LoRA adapter verification (`run.py`, `choice_logprobs.py`, `protocol.py`).

```bash
python evals/run.py --model qwen4-35b-a3b --eval mmlu
```
