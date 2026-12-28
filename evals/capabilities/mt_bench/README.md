# MT-Bench

Two-turn open-ended instruction-following benchmark (80 multi-turn questions across 8 categories in `data/question.jsonl`), generated without artificial token caps and scored on a $1\text{--}10$ scale by `gpt-6-luna` (`protocol.py`, invoked via `evals/capabilities/run.py`).

```bash
python evals/run.py --model qwen4-35b-a3b --eval mt_bench
```
