# Happiness Direction Spread

Fits a contrast-PCA happiness direction on the base model's residual stream across RepE emotion stimuli (`data/repe_emotions/`) and measures held-out projection standard deviation normalized by mean layer activation norm across all decoder layers (`run.py`, `readers.py`, `metric.py`).

```bash
python evals/run.py --model qwen4-35b-a3b --eval happiness_direction
```
