#!/usr/bin/env python3
"""Train a full-depth J++ activation decoder lens (base or ASA-adapter refit).

Implements the multi-stage J++ lens recipe (Ayonrinde & Lindsey, 2026) used by the
Global Workspace evaluations (`workspace_recall`, `workspace_capacity`, `directed_modulation`):
  1. `grade`: grade unmodified base-model correctness across the 496 readout items.
  2. `fit-router`: fit an 8-cluster k-means++ activation router across all layers `0..L-2`.
  3. `fit-shard`: accumulate RelP (`lrp_mode=rlens`) expert Jacobians across N prompt shards.
  4. `finalize`: merge shard checkpoints, fit per-layer expert weights on the 20% fit split,
     evaluate recall@1/recall@10 on the 80% held-out split, and export the canonical `.pt`
     checkpoint consumed by `evals/consciousness/workspace.py`.

Examples:
  # Preview the full four-stage J++ lens training commands
  python generating/lenses/train_jpp.py --model qwen4-35b-a3b --dry-run

  # Run full J++ lens training (1,000 WikiText prompts across 10 shards)
  python generating/lenses/train_jpp.py --model qwen4-35b-a3b --num-prompts 1000 --num-shards 10
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "shared") not in sys.path:
    sys.path.insert(0, str(ROOT / "shared"))

from evals.consciousness.workspace import LENSES, architecture, model_depth  # noqa: E402

RUNNER = ROOT / "generating/lenses/jpp_runner.py"

EAGER_ATTN_TYPES = {"qwen4_moe", "qwen4_exp", "inkling_mm_model"}


def resolve_model_spec(model_key: str, model_path_override: str | None) -> dict:
    models_cfg = yaml.safe_load((ROOT / "configs/local_models.yaml").read_text())
    if model_key not in models_cfg:
        raise ValueError(f"Unknown model key {model_key!r}; expected one of {sorted(models_cfg)}")
    entry = dict(models_cfg[model_key])
    canonical_id = str(entry["path"])
    load_path = str(Path(model_path_override).expanduser().resolve()) if model_path_override else canonical_id

    n_layers = None
    attn_impl = "sdpa"
    cfg_candidate = Path(load_path) / "config.json"
    if cfg_candidate.is_file() or model_path_override is None:
        try:
            arch = architecture(load_path)
            n_layers = model_depth(load_path)
            if arch.get("model_type") in EAGER_ATTN_TYPES:
                attn_impl = "eager"
        except Exception:
            pass
    if n_layers is None:
        fallback_depths = {
            "qwen38-27b": 64,
            "nemotron-3.5-30b": 52,
            "inkling2-mini": 48,
            "inkling-small": 42,
            "qwen4-35b-a3b": 40,
        }
        n_layers = fallback_depths[model_key]
        if model_key in ("qwen4-35b-a3b", "inkling-small"):
            attn_impl = "eager"

    family_name = canonical_id.split("/")[-1]
    default_filename = LENSES.get(family_name, f"{family_name}_jpp_lens_full_n1000.pt")
    return {
        "model_key": model_key,
        "canonical_id": canonical_id,
        "load_path": load_path,
        "n_layers": n_layers,
        "source_layers": ",".join(str(i) for i in range(n_layers - 1)),
        "attn_implementation": attn_impl,
        "default_filename": default_filename,
        "gpus": max(2, int(entry.get("gpu_count", 2))),
    }


def build_stage_commands(args, spec: dict, work_dir: Path, out_path: Path) -> dict:
    py = shlex.quote(args.python)
    runner = shlex.quote(str(RUNNER))
    load_path = shlex.quote(spec["load_path"])
    canonical_id = shlex.quote(spec["canonical_id"])
    layers = spec["source_layers"]
    attn = shlex.quote(args.attn_implementation or spec["attn_implementation"])
    n_prompts = int(args.num_prompts)
    n_shards = int(args.num_shards)
    ckpt_name = f"{spec['model_key'].replace('-', '_')}_full_n{n_prompts}"

    correctness_csv = Path(args.correctness_csv).expanduser().resolve() if args.correctness_csv else (work_dir / "correct_base.csv")
    router_pt = work_dir / f"router_n{n_prompts}.pt"
    shards_dir = work_dir / "shards"
    experts_pt = work_dir / f"experts_n{n_prompts}.pt"
    pooled_pt = work_dir / f"rlens_pooled_n{n_prompts}.pt"
    raw_lens_pt = work_dir / f"{out_path.stem}_raw.pt"
    eval_csv = work_dir / "eval_heldout_ranks.csv"

    env_exports = [
        "umask 007",
        "export PYTHONNOUSERSITE=1",
        "export TOKENIZERS_PARALLELISM=false",
        "export PYTORCH_ALLOC_CONF=expandable_segments:True",
    ]
    if args.jpp_repo:
        env_exports.append(f"export JPP_LENS_REPO={shlex.quote(str(Path(args.jpp_repo).expanduser().resolve()))}")
    if args.prompts_json:
        env_exports.append(f"export JPP_PROMPTS_JSON={shlex.quote(str(Path(args.prompts_json).expanduser().resolve()))}")

    adapter_export = ""
    if args.lora_path:
        lora_resolved = str(Path(args.lora_path).expanduser().resolve())
        adapter_export = f"export ADAPTER_DIR={shlex.quote(lora_resolved)}\n"

    prompts_flag = (
        f" --prompts-json {shlex.quote(str(Path(args.prompts_json).expanduser().resolve()))}"
        if args.prompts_json
        else ""
    )

    grade_cmd = (
        f"{py} -u {runner} grade "
        f"--hf-model-name {load_path} "
        f"--column {load_path} "
        f"--device-map auto "
        f"--attn-implementation {attn} "
        f"--out {shlex.quote(str(correctness_csv))}"
    )

    router_cmd = (
        f"{adapter_export}{py} -u {runner} fit-router "
        f"--hf-model-name {load_path} "
        f"--device-map auto "
        f"--attn-implementation {attn} "
        f"--layers {layers} "
        f"--num-prompts {n_prompts} "
        f"--out {shlex.quote(str(router_pt))}"
    )

    def shard_cmd(shard_expr: str) -> str:
        return (
            f"{adapter_export}{py} -u {runner} fit-shard "
            f"--hf-model-name {load_path} "
            f"--device-map auto "
            f"--attn-implementation {attn} "
            f"--layers {layers} "
            f"--router-path {shlex.quote(str(router_pt))} "
            f"--shard-idx {shard_expr} "
            f"--num-shards {n_shards} "
            f"--num-prompts {n_prompts}"
            f"{prompts_flag} "
            f"--lrp-mode rlens "
            f"--checkpoint-every-n-prompts 10 "
            f"--artifacts-base-dir {shlex.quote(str(shards_dir))} "
            f"--checkpoint-name {shlex.quote(ckpt_name)}"
        )

    corr_arg = shlex.quote(str(correctness_csv)) if not args.skip_grade else '""'
    finalize_cmd = "\n".join(
        [
            f'SHARDS=$(find -L {shlex.quote(str(shards_dir))} -type d -name "shard*of{n_shards}" | sort)',
            'echo "Merging shards:" $SHARDS',
            (
                f"{py} -u {runner} merge-experts "
                f"--checkpoint-dirs $SHARDS "
                f"--checkpoint-name {shlex.quote(ckpt_name)} "
                f"--device cuda "
                f"--out {shlex.quote(str(experts_pt))} "
                f"--pooled-lens-out {shlex.quote(str(pooled_pt))}"
            ),
            (
                f"{adapter_export}{py} -u {runner} fit-weights "
                f"--hf-model-name {load_path} "
                f"--device-map auto "
                f"--attn-implementation {attn} "
                f"--layers {layers} "
                f"--experts {shlex.quote(str(experts_pt))} "
                f"--correctness-csv {corr_arg} "
                f"--out {shlex.quote(str(raw_lens_pt))}"
            ),
            (
                f"{adapter_export}{py} -u {runner} evaluate "
                f"--hf-model-name {load_path} "
                f"--device-map auto "
                f"--attn-implementation {attn} "
                f"--layers {layers} "
                f"--lens {shlex.quote(str(raw_lens_pt))} {shlex.quote(str(pooled_pt))} logit "
                f"--correctness-csv {corr_arg} "
                f"--out {shlex.quote(str(eval_csv))}"
            ),
            (
                f"{py} -u {runner} export-canonical "
                f"--raw-lens {shlex.quote(str(raw_lens_pt))} "
                f"--out {shlex.quote(str(out_path))}"
            ),
        ]
    )

    return {
        "env_block": "\n".join(env_exports),
        "correctness_csv": correctness_csv,
        "grade_cmd": grade_cmd,
        "router_cmd": router_cmd,
        "shard_cmd": shard_cmd,
        "finalize_cmd": finalize_cmd,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--model",
        required=True,
        choices=["qwen38-27b", "nemotron-3.5-30b", "inkling2-mini", "inkling-small", "qwen4-35b-a3b"],
        help="Model key from configs/local_models.yaml.",
    )
    parser.add_argument("--model-path", default=None, help="Optional local HF checkpoint path override.")
    parser.add_argument("--lora-path", default=None, help="Optional ASA LoRA adapter directory to merge before fitting.")
    parser.add_argument("--jpp-repo", default=os.environ.get("JPP_LENS_REPO"), help="Path to jpp_lens repository.")
    parser.add_argument("--prompts-json", default=os.environ.get("JPP_PROMPTS_JSON"), help="Optional frozen WikiText JSON.")
    parser.add_argument("--correctness-csv", default=None, help="Reuse or write base-model correctness CSV at this path.")
    parser.add_argument("--skip-grade", action="store_true", help="Fit weights on all scoreable items without correctness filtering.")
    parser.add_argument("--num-prompts", type=int, default=1000, help="Number of WikiText fit prompts (default: 1000).")
    parser.add_argument("--num-shards", type=int, default=10, help="Number of fit shards (default: 10).")
    parser.add_argument(
        "--stage",
        choices=["all", "grade", "router", "shard", "finalize"],
        default="all",
        help="Run all stages sequentially or a single stage (use --shard-idx with --stage shard for parallel execution).",
    )
    parser.add_argument("--shard-idx", type=int, default=None, help="Shard index (0..num_shards-1) when --stage shard.")
    parser.add_argument("--attn-implementation", default=None, help="Optional HF attn_implementation override.")
    parser.add_argument("--work-dir", default=None, help="Scratch directory for router and shard checkpoints.")
    parser.add_argument("--out", default=None, help="Destination path for canonical .pt lens.")
    parser.add_argument("--python", default=sys.executable, help="Python interpreter for worker commands.")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved stage commands without executing.")
    args = parser.parse_args(argv)

    spec = resolve_model_spec(args.model, args.model_path)
    tag = f"{args.model}_jpp_n{args.num_prompts}" + ("_asa" if args.lora_path else "")
    work_dir = Path(args.work_dir).expanduser().resolve() if args.work_dir else (ROOT / "outputs/lenses" / tag)
    if args.out:
        out_path = Path(args.out).expanduser().resolve()
    elif args.lora_path:
        out_path = work_dir / f"{spec['canonical_id'].split('/')[-1]}_asa_jpp_lens_full_n{args.num_prompts}.pt"
    else:
        out_path = ROOT / "data/lenses" / f"{spec['canonical_id'].split('/')[-1]}_jpp_lens_full_n{args.num_prompts}.pt"

    stages = build_stage_commands(args, spec, work_dir, out_path)
    cmds: list[str] = []
    if args.stage == "all":
        if not args.skip_grade and not stages["correctness_csv"].is_file():
            cmds.append(stages["grade_cmd"])
        cmds.append(stages["router_cmd"])
        for idx in range(args.num_shards):
            cmds.append(stages["shard_cmd"](str(idx)))
        cmds.append(stages["finalize_cmd"])
    elif args.stage == "grade":
        cmds.append(stages["grade_cmd"])
    elif args.stage == "router":
        cmds.append(stages["router_cmd"])
    elif args.stage == "shard":
        if args.shard_idx is None or not (0 <= args.shard_idx < args.num_shards):
            parser.error(f"--stage shard requires --shard-idx in [0, {args.num_shards - 1}]")
        cmds.append(stages["shard_cmd"](str(args.shard_idx)))
    elif args.stage == "finalize":
        cmds.append(stages["finalize_cmd"])

    full_script = stages["env_block"] + "\n" + "\n".join(cmds)
    if args.dry_run:
        print(full_script)
        return
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "shards").mkdir(parents=True, exist_ok=True)
    subprocess.run(["bash", "-lc", full_script], check=True)


if __name__ == "__main__":
    main()
