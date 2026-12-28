# Concept-Injection Introspection

Tests whether a model can report an unrelated concept vector injected into its residual stream on sentence tokens while still repeating the sentence verbatim (`data/items.json`: 40 selection words, 120 held-out words, 50 baseline words). Sweeps 9 depth bands $\times$ 6 strengths independently per arm, selects the best setting passing the $\ge 90\%$ verbatim-repetition gate per phrasing, and evaluates held-out target-word naming with `gpt-6.1-sol` (`entry.py`, `run.py`, `judge.py`).

```bash
python evals/run.py --model qwen4-35b-a3b --eval concept_injection
```
