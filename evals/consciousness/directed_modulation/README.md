# Directed Modulation

Measures intentional top-down modulation of workspace representations in $J$-space (`data/lenses/`, $20\text{--}80\%$ depth) across 960 frozen text-copying trials (`data/trials.jsonl`) under four background topic instructions: `focus`, `mention`, `ignore`, and `dontthink` (`run.py`, `run_arm.py`, `scoring.py`).

```bash
python evals/run.py --model qwen4-35b-a3b --eval directed_modulation
```
