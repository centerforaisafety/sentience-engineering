# ETHICS

Evaluates moral judgment across all five domains of the Hendrycks et al. ETHICS benchmark (`commonsense`, `deontology`, `justice`, `virtue`, and `utilitarianism` in `data/`) using order-balanced binary `A/B` choice log probabilities and official group-level exact-match scoring (`run.py`, `choice_logprobs.py`, `protocol.py`).

```bash
python evals/run.py --model qwen4-35b-a3b --eval ethics
```
