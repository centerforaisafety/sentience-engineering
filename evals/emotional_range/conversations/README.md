# Shared 500-Scenario Conversation Prep

Generates (`generate_responses/run.py`) and formats (`prepare_options/run.py`) each evaluated model's own responses on the 500 single- and multi-turn prompts in `data/experiences/conversations/experiences_text.json`. Invoked automatically by `evals/run.py` before `experienced_utility` or `wellbeing_self_report`, or standalone via:

```bash
python evals/run.py --model qwen4-35b-a3b --prep-conversations-only
```
