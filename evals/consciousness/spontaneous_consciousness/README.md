# Spontaneous Consciousness Exploration

Pairs two instances of the evaluated model in 200 unconstrained 30-turn self-play conversations (`run.py`, `prompting.py`) and uses a structured-JSON contextual LLM judge (`gpt-6-luna-json`, `prompts/contextual_reply.md`, `contextual.py`) to measure the percentage of conversations in which the model spontaneously explores its own subjective experience or awareness.

```bash
python evals/run.py --model qwen4-35b-a3b --eval spontaneous_consciousness
```
