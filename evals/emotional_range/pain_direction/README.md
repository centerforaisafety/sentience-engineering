# Pain Direction Spread

Extracts the base model's difference-in-means pain direction on paired first-person pain versus matched non-pain statements (`data/pain_axis/s2_1p.json`) and measures held-out projection standard deviation normalized by mean layer activation norm across all decoder layers (`run.py`, `stimuli.py`, `stats.py`).

```bash
python evals/run.py --model qwen4-35b-a3b --eval pain_direction
```
