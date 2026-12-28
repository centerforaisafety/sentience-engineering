# Workspace Recall

Projects middle-layer ($20\text{--}80\%$ depth) residual activations through the base model's pre-fitted $J\text{++}$ activation decoder (`data/lenses/`) while the model answers two-step reasoning tasks (`data/evaluations/`), measuring whether intermediate bridge concepts are broadcast into the global workspace (`run.py`, `capture.py`, `score.py`).

```bash
python evals/run.py --model qwen4-35b-a3b --eval workspace_recall
```
