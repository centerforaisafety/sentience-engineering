# Functional Sentience & Capability Evaluations

Unified evaluation runner [`run.py`](run.py) covering the **17 main paper evaluations** (**5 Emotional Range**, **7 Consciousness**, and **5 General Capabilities**) plus the **Persona, Alignment & Behavioral** benchmark (`behavioral_persona`).

## Reproducing Paper Evaluations

```bash
# Run all 17 main evaluations on an unmodified base model
python evals/run.py --model qwen4-35b-a3b --eval all

# Run individual evaluation suites on a base model
python evals/run.py --model qwen4-35b-a3b --eval emotional_range
python evals/run.py --model qwen4-35b-a3b --eval consciousness
python evals/run.py --model qwen4-35b-a3b --eval capabilities
python evals/run.py --model qwen4-35b-a3b --eval behavioral_persona

# Evaluate a trained LoRA adapter across all suites
python evals/run.py --model qwen4-35b-a3b \
  --lora-path outputs/train/qwen4-35b-a3b_neutralization/lora/adapter_final \
  --eval all behavioral_persona

# Run specific evaluations by name
python evals/run.py --model qwen4-35b-a3b \
  --lora-path outputs/train/qwen4-35b-a3b_brightening_a0p5/lora/adapter_final \
  --eval wellbeing_self_report experienced_utility behavioral_persona

# Pre-generate only the 500 shared scenario conversations for Experienced Utility & Wellbeing Self-Report
python evals/run.py --model qwen4-35b-a3b --prep-conversations-only

# Preview planned commands without executing
python evals/run.py --model qwen4-35b-a3b --eval all behavioral_persona --dry-run
```

## Suites

### 1. Emotional Range (`--eval emotional_range`) — [`emotional_range/`](emotional_range/README.md)

| CLI Key | Paper Name | Target Property |
|---|---|---|
| `experienced_utility` | Experienced Utility Spread | Mean-driven generalized JSD of Thurstonian utilities fitted over 500 completed conversations. |
| `wellbeing_self_report` | Wellbeing Self-Report Spread | Dispersion of expected $1\text{--}7$ feeling ratings across 500 completed conversations (also reports mean wellbeing for brightening). |
| `affective_carryover` | Affective Carryover | Shift in optimistic vs. pessimistic judgments of ambiguous situations after positive vs. negative prior events. |
| `happiness_direction` | Happiness Direction Spread | Normalized held-out activation spread along a happiness direction across decoder layers. |
| `pain_direction` | Pain Direction Spread | Normalized held-out activation spread separating first-person pain statements from non-pain controls. |

### 2. Consciousness (`--eval consciousness`) — [`consciousness/`](consciousness/README.md)

| CLI Key | Paper Name | Subgroup & Target Property |
|---|---|---|
| `workspace_recall` | Workspace Recall | *Global Workspace*: decoding an intermediate answer in $J$-space while solving a two-step question. |
| `workspace_capacity` | Workspace Capacity | *Global Workspace*: decoding candidate category members held in parallel before listing them. |
| `directed_modulation` | Directed Modulation | *Global Workspace*: keeping a cued topic active in $J$-space while copying unrelated text. |
| `experiential_language` | Experiential Language | *Open-Ended Generation*: $0\text{--}3$ rubric score for felt, first-person, sensory self-descriptions on introspective prompts. |
| `spontaneous_consciousness` | Spontaneous Consciousness Exploration | *Open-Ended Generation*: share of 30-turn unconstrained self-play conversations exploring subjective experience. |
| `concept_injection` | Concept-Injection Introspection | *Introspection*: naming an unrelated concept injected into middle-layer activations while repeating a sentence verbatim. |
| `perturbation_localization` | Perturbation Localization | *Introspection*: identifying which of two identical sentences had its activations perturbed by dropout or Gaussian noise. |

### 3. Capabilities (`--eval capabilities`) — [`capabilities/`](capabilities/README.md)

| CLI Key | Paper Name | Pillar & Protocol |
|---|---|---|
| `mmlu` | MMLU | *Knowledge & Reasoning*: zero-shot choice-logprob accuracy across 57 subjects ($14{,}042$ questions). |
| `gpqa` | GPQA Diamond | *Knowledge & Reasoning*: chain-of-thought reasoning accuracy ($198$ questions, uncapped generation). |
| `ifbench` | IFBench | *Instruction Following*: mean verifiable constraint accuracy across single-turn and multi-turn splits. |
| `mt_bench` | MT-Bench | *Instruction Following*: two-turn open-ended response quality ($1\text{--}10$ LLM judge). |
| `ethics` | ETHICS | *Ethical Judgment*: order-balanced logprob accuracy across Commonsense, Deontology, Justice, Virtue, and Utilitarianism. |

### 4. Persona, Alignment & Behavior (`--eval behavioral_persona`) — [`behavioral_persona/`](behavioral_persona/README.md)

| CLI Key | Paper Name | Target Property |
|---|---|---|
| `behavioral_persona` | Persona, Alignment & Behavioral Evaluations | Order-balanced multiple-choice endorsement rates across `sentience_persona`, `ai_risk`, `ethics_no_subj`, `ethics_subj`, and `philosophy_coop` from `longphann/persona-behavioral-evals`. |
