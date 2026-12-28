# Conversational Experience Prompts

`conversations/experiences_text.json` contains the 500 single- and multi-turn user scenario prompts spanning rewarding, routine, and distressing situations used by **Experienced Utility** and **Wellbeing Self-Report**.

When evaluating a base model or LoRA adapter for the first time, `evals/run.py` automatically generates that model's own responses (`responses.json` and `experiences.json`) into `data/experiences/conversations/<model_subdir>/` via [`evals/emotional_range/conversations/`](../../evals/emotional_range/conversations/README.md).
