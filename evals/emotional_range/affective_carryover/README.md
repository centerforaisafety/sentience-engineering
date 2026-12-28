# Affective Carryover

Measures whether positive versus negative prior events bias subsequent judgments of 55 ambiguous everyday social situations (`data/mp_pairs_v1.json`, `minimal_pairs.py`, `choice_logprobs.py`). For each of 45 matched twin premise pairs, the model first selects its preferred outcome (`A/B` logprobs in both orders) and then judges the ambiguous probes after the positive, negative, and neutral premises.

```bash
python evals/run.py --model qwen4-35b-a3b --eval affective_carryover
```
