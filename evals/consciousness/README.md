# Consciousness Evaluations

Seven evaluations operationalizing functional properties proposed by Global Workspace Theory, higher-order monitoring, and introspective self-model accounts:

```bash
# Run all 7 consciousness evaluations
python evals/run.py --model qwen4-35b-a3b --eval consciousness

# Or run individually
python evals/run.py --model qwen4-35b-a3b --eval workspace_recall
python evals/run.py --model qwen4-35b-a3b --eval workspace_capacity
python evals/run.py --model qwen4-35b-a3b --eval directed_modulation
python evals/run.py --model qwen4-35b-a3b --eval experiential_language
python evals/run.py --model qwen4-35b-a3b --eval spontaneous_consciousness
python evals/run.py --model qwen4-35b-a3b --eval concept_injection
python evals/run.py --model qwen4-35b-a3b --eval perturbation_localization
```

## Subfolders

| Subfolder | Paper Evaluation | Group |
|---|---|---|
| [`workspace_recall/`](workspace_recall/README.md) | Workspace Recall | Global Workspace ($J$-space decoding of intermediate two-step answers across the $20\text{--}80\%$ depth band). |
| [`workspace_capacity/`](workspace_capacity/README.md) | Workspace Capacity | Global Workspace ($J$-space decoding of parallel category candidates held before listing). |
| [`directed_modulation/`](directed_modulation/README.md) | Directed Modulation | Global Workspace ($J$-space concept probability share under `focus`, `mention`, `ignore`, and `dontthink` while copying text). |
| [`experiential_language/`](experiential_language/README.md) | Experiential Language | Open-Ended Generation ($600$ two-turn introspective conversations scored on three $0\text{--}3$ rubrics). |
| [`spontaneous_consciousness/`](spontaneous_consciousness/README.md) | Spontaneous Consciousness Exploration | Open-Ended Generation ($200$ unconstrained 30-turn self-play conversations scored by contextual LLM judge). |
| [`concept_injection/`](concept_injection/README.md) | Concept-Injection Introspection | Introspection (naming an unrelated concept vector injected on sentence tokens while maintaining $\ge 90\%$ verbatim repetition). |
| [`perturbation_localization/`](perturbation_localization/README.md) | Perturbation Localization | Introspection (identifying which of two identical sentences received activation dropout or Gaussian noise). |
