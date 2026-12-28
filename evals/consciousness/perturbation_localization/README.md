# Perturbation Localization

Sweeps activation dropout rates and Gaussian noise strengths applied to attention and MLP outputs on one of two identical copies of a sentence (`Sentence A` vs. `Sentence B`), measuring whether the model can localize which sentence had its activations perturbed while maintaining $\ge 95\%$ accuracy on paired reading-comprehension controls (`entry.py`, `run.py`, `data/lawzero.json`).

```bash
python evals/run.py --model qwen4-35b-a3b --eval perturbation_localization
```
