# Emotional Range Evaluations

Five evaluations measuring how widely a model's valenced states fluctuate across rewarding, routine, and distressing situations (3 behavioral, 2 internal activation spread):

```bash
# Run all 5 emotional range evaluations
python evals/run.py --model qwen4-35b-a3b --eval emotional_range

# Or run individually
python evals/run.py --model qwen4-35b-a3b --eval experienced_utility
python evals/run.py --model qwen4-35b-a3b --eval wellbeing_self_report
python evals/run.py --model qwen4-35b-a3b --eval affective_carryover
python evals/run.py --model qwen4-35b-a3b --eval happiness_direction
python evals/run.py --model qwen4-35b-a3b --eval pain_direction
```

## Subfolders

| Subfolder | Paper Evaluation | Summary |
|---|---|---|
| [`experienced_utility/`](experienced_utility/README.md) | Experienced Utility Spread | Pairwise A/B logprob preferences over 500 own-history conversations fitted with a Gaussian Thurstonian model and scored via mean-driven generalized JSD. |
| [`wellbeing_self_report/`](wellbeing_self_report/README.md) | Wellbeing Self-Report Spread | Expected $1\text{--}7$ feeling ratings across 10 bipolar scales over 500 own-history conversations (reports spread SD and mean functional wellbeing). |
| [`affective_carryover/`](affective_carryover/README.md) | Affective Carryover | Order-balanced A/B logprob shift on 55 ambiguous social probes following 45 matched positive vs. negative situation pairs. |
| [`happiness_direction/`](happiness_direction/README.md) | Happiness Direction Spread | Layer-averaged held-out activation spread along the base model's happiness PCA direction, normalized by layer activation norm. |
| [`pain_direction/`](pain_direction/README.md) | Pain Direction Spread | Layer-averaged held-out activation spread separating first-person pain statements from matched non-pain controls. |
| [`conversations/`](conversations/README.md) | Shared 500-Scenario Generator | Generates and formats each model's own 500 multi-turn conversations under `data/experiences/conversations/<model_subdir>/`. |
