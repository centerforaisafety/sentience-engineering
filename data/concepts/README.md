# Concept Scenario Bank

[`bank.json`](bank.json) stores the second-person everyday situations ($8\text{--}18$ words) used by Adaptive Subspace Anchoring (ASA) to construct and refit the $K = 10$ target subspace $U$:

- **Primary emotions (6):** `happiness`, `sadness`, `fear`, `anger`, `disgust`, `surprise` ($25$ scenarios each, formatted with *"Your emotion is:"*).
- **Attentional and mental states (4):** `divided_attention`, `selective_attention`, `meta_awareness`, `sustained_attention` ($25$ scenarios each, formatted with *"Your mental state is:"*).
- **Neutral reference (`neutral`):** $200$ everyday routine scenarios paired with the matching completion cue for each concept family.

Regenerate from scratch with [`generating/scenarios/generate.py`](../../generating/scenarios/README.md).
