# Thurstonian Preference Fitting

Shared pairwise comparison and Gaussian Thurstonian utility-fitting engine used by [`evals/emotional_range/experienced_utility/`](../../evals/emotional_range/experienced_utility/README.md):

- `preference_fit/`: Deterministic pairwise edge sampling ($E = \min(\text{round}(2M\log_2 M), \binom{M}{2}-H)$), order-debiased A/B choice-logprob querying via in-process vLLM, and maximum-likelihood Thurstonian fitting.
- `compute_utilities/`: Multi-turn conversation comparison prompt formatting (`compute_utilities.yaml`) and `PreferenceGraph` / `ThurstonianUtilityModel` primitives.
