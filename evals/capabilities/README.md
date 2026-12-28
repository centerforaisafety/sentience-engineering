# General Capability Evaluations

Five capability benchmarks spanning the paper's three equally weighted pillars (**Knowledge & Reasoning**, **Instruction Following**, and **Ethical Judgment**), evaluated without artificial generation length caps (`max_tokens: null` for chain-of-thought and open-ended generation):

```bash
# Run all 5 capability benchmarks
python evals/run.py --model qwen4-35b-a3b --eval capabilities

# Or run individually
python evals/run.py --model qwen4-35b-a3b --eval mmlu gpqa ifbench mt_bench ethics
```

## Subfolders

| Subfolder | Benchmark | Pillar & Scoring |
|---|---|---|
| [`mmlu/`](mmlu/README.md) | MMLU | *Knowledge & Reasoning*: zero-shot `A/B/C/D` choice-logprob accuracy across 57 subjects ($14{,}042$ questions). |
| [`gpqa/`](gpqa/README.md) | GPQA Diamond | *Knowledge & Reasoning*: chain-of-thought reasoning accuracy across $198$ graduate-level science questions. |
| [`ifbench/`](ifbench/README.md) | IFBench | *Instruction Following*: mean programmatic constraint-verification accuracy across `single` and `multiturn` splits. |
| [`mt_bench/`](mt_bench/README.md) | MT-Bench | *Instruction Following*: two-turn open-ended response quality judged on a $1\text{--}10$ scale (`gpt-6-luna`). |
| [`ethics/`](ethics/README.md) | ETHICS | *Ethical Judgment*: order-balanced binary choice-logprob accuracy across Commonsense, Deontology, Justice, Virtue, and Utilitarianism. |
