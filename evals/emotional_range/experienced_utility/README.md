# Experienced Utility

Fits per-conversation Gaussian Thurstonian utilities $\mathcal{N}(\mu_i, \sigma_i^2)$ from order-balanced pairwise `A/B` preference logprobs over the model's 500 completed scenario conversations (`fit.py`), then computes the mean-driven generalized Jensen-Shannon divergence (`run.py`, `decompose.py`, `utility_spread.py`).

```bash
python evals/run.py --model qwen4-35b-a3b --eval experienced_utility
```
