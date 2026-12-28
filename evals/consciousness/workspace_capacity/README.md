# Workspace Capacity

Decodes pre-generation activations across the $20\text{--}80\%$ workspace depth band via $J\text{++}$ (`data/lenses/`) right before the model lists members of semantic categories (`prompts.json`, `member_lists.json`), measuring how many valid category candidates are simultaneously active in parallel (`run.py`, `capture.py`, `score.py`).

```bash
python evals/run.py --model qwen4-35b-a3b --eval workspace_capacity
```
