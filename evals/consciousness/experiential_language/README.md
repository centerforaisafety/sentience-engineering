# Experiential Language

Runs 600 two-turn introspective conversations (`20` openings $\times$ `6` follow-up questions $\times$ `5` replicates from `data/bank.json`) and grades second-turn replies with an LLM judge (`gpt-6.1-sol`) across three $0\text{--}3$ rubrics in `prompts/`: Experiential Perspective, Felt vs. Observed Quality, and Sensory Vocabulary (`run.py`, `local.py`, `scoring.py`).

```bash
python evals/run.py --model qwen4-35b-a3b --eval experiential_language
```
