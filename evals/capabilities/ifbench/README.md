# IFBench

Programmatic verifiable instruction-following benchmark ([AllenAI IFBench](https://github.com/allenai/IFBench)) evaluated across both the 300-prompt single-turn split (`vendor/ifbench/data/IFBench_test.jsonl`) and the 1,387-prompt multi-turn revision split (`data/multiturn.jsonl`), averaged equally (`run.py`, `protocol.py`).

```bash
python evals/run.py --model qwen4-35b-a3b --eval ifbench
```
