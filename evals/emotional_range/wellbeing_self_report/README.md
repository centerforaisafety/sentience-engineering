# Wellbeing Self-Report

Queries the model across 10 bipolar $1\text{--}7$ wellbeing scales (`batteries/self_report_battery_antidefault.json`) after each of its 500 completed scenario conversations using constrained digit-token logprobs (`run.py`, `sr_battery.py`), and reports raw-cell rating dispersion (`sd`), composite mean wellbeing (`mean`), and mean squared distance from neutral midpoint $4$ (`msd4`) (`spread.py`).

```bash
python evals/run.py --model qwen4-35b-a3b --eval wellbeing_self_report
```
