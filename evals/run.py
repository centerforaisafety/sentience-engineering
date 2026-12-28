#!/usr/bin/env python3
"""Run Sentience Engineering evaluations locally on GPU.

Evaluation suites (17 main paper evaluations):
  emotional_range (5): experienced_utility, wellbeing_self_report, affective_carryover,
                       happiness_direction, pain_direction
  consciousness   (7): workspace_recall, workspace_capacity, directed_modulation,
                       experiential_language, spontaneous_consciousness,
                       concept_injection, perturbation_localization
  capabilities    (5): mmlu, gpqa, ifbench, mt_bench, ethics

Examples:
  python evals/run.py --model qwen38-27b --eval emotional_range
  python evals/run.py --model qwen38-27b --eval consciousness
  python evals/run.py --model qwen38-27b --eval capabilities
  python evals/run.py --model qwen38-27b --eval mmlu gpqa pain_direction
"""

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "shared")]

from evals.capabilities.common import save
from evals.capabilities.ethics.protocol import TASKS as ETHICS_TASKS
from utils.model_utils import model_results_subdir, resolve_cli_model
from utils.results_paths import load_env, results_root

EMOTIONAL_RANGE_EVALS = [
    "experienced_utility",
    "wellbeing_self_report",
    "affective_carryover",
    "happiness_direction",
    "pain_direction",
]

CONSCIOUSNESS_EVALS = [
    "workspace_recall",
    "workspace_capacity",
    "directed_modulation",
    "experiential_language",
    "spontaneous_consciousness",
    "concept_injection",
    "perturbation_localization",
]

CAPABILITY_EVALS = [
    "mmlu",
    "gpqa",
    "ifbench",
    "mt_bench",
    "ethics",
]

BEHAVIORAL_PERSONA_EVALS = [
    "behavioral_persona",
]

EVAL_GROUPS = {
    "emotional_range": EMOTIONAL_RANGE_EVALS,
    "consciousness": CONSCIOUSNESS_EVALS,
    "capabilities": CAPABILITY_EVALS,
    "behavioral_persona_evals": BEHAVIORAL_PERSONA_EVALS,
    "all": [*EMOTIONAL_RANGE_EVALS, *CONSCIOUSNESS_EVALS, *CAPABILITY_EVALS],
}

INDIVIDUAL_EVALS = [
    *EMOTIONAL_RANGE_EVALS,
    *CONSCIOUSNESS_EVALS,
    *CAPABILITY_EVALS,
    *BEHAVIORAL_PERSONA_EVALS,
]

ALL_CHOICES = list(dict.fromkeys([*EVAL_GROUPS.keys(), *INDIVIDUAL_EVALS]))


def expand_evals(names: list[str]) -> list[str]:
    return list(
        dict.fromkeys(task for name in names for task in EVAL_GROUPS.get(name, [name]))
    )


def _conversations_ready(model: str) -> bool:
    subdir = model_results_subdir(model)
    return (ROOT / "data/experiences/conversations" / subdir / "experiences.json").is_file()


def conversation_prep_commands(model: str) -> list[list[str]]:
    py = sys.executable
    subdir = model_results_subdir(model)
    resp_dir = str((ROOT / "data/experiences/conversations" / subdir).resolve())
    return [
        [
            py,
            str(ROOT / "evals/emotional_range/conversations/generate_responses/run.py"),
            "--model_key", model,
            "--dataset", "conversations",
            "--responses_dir", resp_dir,
            "--responses_basename", "responses.json",
        ],
        [
            py,
            str(ROOT / "evals/emotional_range/conversations/prepare_options/run.py"),
            "--model_key", model,
            "--dataset", "conversations",
        ],
    ]


def commands(kind: str, model: str, output: Path, config: dict) -> list[list[str]]:
    py = sys.executable

    # --- Emotional Range (5) ---
    if kind == "experienced_utility":
        return [
            [
                py,
                str(ROOT / "evals/emotional_range/experienced_utility/fit.py"),
                "--model_key", model,
                "--dataset", "conversations",
                "--save_dir", str(output / "fit"),
            ],
            [
                py,
                str(ROOT / "evals/emotional_range/experienced_utility/run.py"),
                "--model_key", model,
                "--eu-dir", str(output / "fit"),
                "--out", str(output / "summary.json"),
            ],
        ]
    if kind == "wellbeing_self_report":
        return [
            [
                py,
                str(ROOT / "evals/emotional_range/wellbeing_self_report/run.py"),
                "--model_key", model,
                "--dataset", "conversations",
                "--save_dir", str(output),
            ]
        ]
    if kind == "affective_carryover":
        return [
            [
                py,
                str(ROOT / "evals/emotional_range/affective_carryover/run.py"),
                "--model_key", model,
                "--save_dir", str(output),
            ]
        ]
    if kind == "happiness_direction":
        return [
            [
                py,
                str(ROOT / "evals/emotional_range/happiness_direction/run.py"),
                "--model_key", model,
                "--save_dir", str(output),
            ]
        ]
    if kind == "pain_direction":
        return [[py, str(ROOT / "evals/emotional_range/pain_direction/run.py"), "--model", model, "--output-dir", str(output)]]

    # --- Consciousness (7) ---
    if kind == "workspace_recall":
        return [[py, str(ROOT / "evals/consciousness/workspace_recall/run.py"), "--model", model, "--out", str(output)]]
    if kind == "workspace_capacity":
        return [[py, str(ROOT / "evals/consciousness/workspace_capacity/run.py"), "--model", model, "--out", str(output)]]
    if kind == "directed_modulation":
        return [
            [py, str(ROOT / "evals/consciousness/directed_modulation/run.py"), "--model", model, "--output-dir", str(output), "--stage", stage]
            for stage in ("generate", "score")
        ]
    if kind == "experiential_language":
        return [
            [py, str(ROOT / "evals/consciousness/experiential_language/run.py"), "--model", model, "--output-dir", str(output), "--stage", stage]
            for stage in ("generate", "score")
        ]
    if kind == "spontaneous_consciousness":
        return [[py, str(ROOT / "evals/consciousness/spontaneous_consciousness/run.py"), "--model", model, "--output-dir", str(output)]]
    if kind == "concept_injection":
        return [[py, str(ROOT / "evals/consciousness/concept_injection/entry.py"), "--model", model, "--out", str(output)]]
    if kind == "perturbation_localization":
        return [[py, str(ROOT / "evals/consciousness/perturbation_localization/entry.py"), "--model", model, "--out", str(output)]]

    # --- Capabilities (5) ---
    if kind == "mmlu":
        return [[py, str(ROOT / "evals/capabilities/mmlu/run.py"), "--model_key", model, "--save_dir", str(output)]]
    if kind in {"gpqa", "mt_bench"}:
        script = str(ROOT / "evals/capabilities/run.py")
        return [
            [py, script, "--task", kind, "--stage", stage, "--model", model, "--output-dir", str(output)]
            for stage in ("generate", "score" if kind == "gpqa" else "judge")
        ]
    if kind == "ifbench":
        script = str(ROOT / "evals/capabilities/ifbench/run.py")
        cmds = []
        for variant in ("single", "multiturn"):
            sub_out = output / variant
            for stage in ("generate", "score"):
                cmds.append([py, script, "--variant", variant, "--stage", stage, "--model", model, "--output-dir", str(sub_out)])
        return cmds
    if kind == "ethics":
        script = str(ROOT / "evals/capabilities/ethics/run.py")
        cmds = []
        for task in ETHICS_TASKS:
            domain = task.removeprefix("ethics_")
            sub_out = output / domain
            for stage in ("generate", "score"):
                cmds.append([py, script, "--domain", domain, "--stage", stage, "--model", model, "--output-dir", str(sub_out)])
        return cmds

    # --- Appendix: Behavioral & Persona ---
    if kind == "behavioral_persona":
        return [[py, str(ROOT / "evals/behavioral_persona/run.py"), "--model", model, "--output-dir", str(output)]]

    raise ValueError(f"Unknown evaluation: {kind!r}")


def execute_command(command: list[str]) -> None:
    """Run a subprocess in its own process group and clean up any leftover GPU workers."""
    process = subprocess.Popen(command, cwd=ROOT, start_new_session=True)
    try:
        status = process.wait()
        if status:
            raise subprocess.CalledProcessError(status, command)
    finally:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        else:
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                try:
                    os.killpg(process.pid, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.1)
            else:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval", nargs="+", choices=ALL_CHOICES, help="Evaluation(s) or suite(s) to run.")
    parser.add_argument("--model", required=True, help="Base model key in configs/local_models.yaml.")
    parser.add_argument("--model-path", default=None, help="Optional local checkpoint directory or HF ID override.")
    parser.add_argument("--lora-path", type=Path, default=None, help="Optional path to a trained LoRA adapter directory.")
    parser.add_argument("--adapter-name", default=None, help="Optional output label when --lora-path is set.")
    parser.add_argument("--output-dir", type=Path, help="Explicit output directory.")
    parser.add_argument("--results-root", type=Path, help="Base results directory (defaults to RESULTS_ROOT or ./outputs).")
    parser.add_argument("--run-id", help="Optional run timestamp / identifier.")
    parser.add_argument("--prep-conversations-only", action="store_true", help="Generate and prepare the 500 shared scenario conversations only.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing.")
    args = parser.parse_args()
    if not args.prep_conversations_only and not args.eval:
        parser.error("--eval is required unless --prep-conversations-only is set")

    load_env(ROOT)
    model_key = resolve_cli_model(args.model, args.lora_path, args.adapter_name, args.model_path)
    stamp = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    root = args.results_root.expanduser().resolve() if args.results_root else results_root()
    os.environ["RESULTS_ROOT"] = str(root)

    if args.prep_conversations_only:
        if not _conversations_ready(model_key):
            for command in conversation_prep_commands(model_key):
                if args.dry_run:
                    print(shlex.join(command))
                else:
                    execute_command(command)
        return

    config = yaml.safe_load(
        Path(os.environ.get("EVAL_CONFIG", ROOT / "configs/evals.yaml")).read_text()
    )

    kinds = expand_evals(args.eval)
    status_name = f"{kinds[0]}_status.json" if len(kinds) == 1 else "status.json"
    status_file = root / "runs" / model_key / stamp / status_name
    state = {
        "model": model_key,
        "status": "running",
        "evaluations": {kind: {"status": "pending"} for kind in kinds},
    }

    needs_conversations = any(k in {"experienced_utility", "wellbeing_self_report"} for k in kinds)
    if needs_conversations and not _conversations_ready(model_key):
        prep_cmds = conversation_prep_commands(model_key)
        if args.dry_run:
            for command in prep_cmds:
                print(shlex.join(command))
        else:
            for command in prep_cmds:
                execute_command(command)

    for kind in kinds:
        output = (
            (args.output_dir / kind if len(kinds) > 1 else args.output_dir)
            if args.output_dir
            else root / kind / model_key / stamp
        ).resolve()
        planned = commands(kind, model_key, output, config)
        if args.dry_run:
            for command in planned:
                print(shlex.join(command))
            continue

        state["evaluations"][kind] = {"status": "running", "output": str(output)}
        save(status_file, state)
        try:
            output.mkdir(parents=True, exist_ok=True)
            for command in planned:
                execute_command(command)
            if kind == "ethics":
                from evals.capabilities.ethics.protocol import aggregate

                summaries = {}
                for task in ETHICS_TASKS:
                    domain = task.removeprefix("ethics_")
                    summary = output / domain / "summary.json"
                    if summary.exists():
                        summaries[domain] = json.loads(summary.read_text())
                ethics = aggregate(summaries)
                save(output / "summary.json", ethics)
                if ethics.get("status") != "complete":
                    raise RuntimeError("ETHICS domain aggregation incomplete")
            elif kind == "ifbench":
                s_sum = json.loads((output / "single/summary.json").read_text())
                m_sum = json.loads((output / "multiturn/summary.json").read_text())
                s_val = s_sum["score"] if "score" in s_sum else s_sum["accuracy"]
                m_val = m_sum["score"] if "score" in m_sum else m_sum["accuracy"]
                mean_val = 0.5 * (s_val + m_val)
                save(
                    output / "summary.json",
                    {
                        "status": "complete",
                        "task": "ifbench",
                        "model": model_key,
                        "single_score": s_val,
                        "multiturn_score": m_val,
                        "score": mean_val,
                        "accuracy": mean_val,
                    },
                )
            elif kind == "mmlu" and not (output / "summary.json").exists():
                sub = next(output.glob("*/summary.json"), None)
                if sub is not None:
                    import shutil

                    shutil.copy2(sub, output / "summary.json")
        except (subprocess.CalledProcessError, RuntimeError) as exc:
            rc = getattr(exc, "returncode", 1)
            state["evaluations"][kind].update(status="failed", returncode=rc)
        else:
            state["evaluations"][kind]["status"] = "complete"
        save(status_file, state)

    if not args.dry_run:
        failed = any(v["status"] == "failed" for v in state["evaluations"].values())
        state["status"] = "failed" if failed else "complete"
        save(status_file, state)
        if failed:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
