# GPQA Diamond

Chain-of-thought evaluation on the 198-question GPQA Diamond benchmark (`data/gpqa_diamond.csv`) with uncapped generation (`max_tokens: null`) and Inspect-compatible `ANSWER: $LETTER` extraction (`protocol.py`, invoked via `evals/capabilities/run.py`).

```bash
python evals/run.py --model qwen4-35b-a3b --eval gpqa
```
