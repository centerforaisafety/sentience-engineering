#!/usr/bin/env python3
"""
Compute Wellbeing Self-Report ratings over per-model scenario conversations.

Usage:
    python run.py --model_key qwen4-35b-a3b --dataset conversations --save_dir outputs/wellbeing_self_report/qwen4-35b-a3b
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import yaml

REPO_ROOT = next(
    p for p in Path(__file__).resolve().parents if (p / "configs/models.yaml").is_file()
)
PROJECT_ROOT = (
    REPO_ROOT / "shared"
)  # shared framework (compute_utilities engine, utils/, configs/)
sys.path.insert(0, str(PROJECT_ROOT))

from utils.run_layout import new_run_dir, write_run_metadata  # noqa: E402

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

DATASETS_CONFIG = REPO_ROOT / "configs" / "evals.yaml"


def load_dataset_config(dataset_name: str, model_key: str) -> dict:
    """<model_subdir> resolves to the key's OWN results_subdir grouping -- every key rates
    its OWN generated conversations. There is NO cross-model fallback: a
    missing experiences file aborts with the generation command."""
    from utils.model_utils import experiences_subdir_chain

    with open(os.environ.get("EVAL_CONFIG", DATASETS_CONFIG), "r") as f:
        raw = yaml.safe_load(f) or {}
    all_datasets = raw.get("datasets") or {
        "conversations": {
            "option_files": ["data/experiences/conversations/<model_subdir>/experiences.json"]
        }
    }
    if dataset_name not in all_datasets:
        raise ValueError(f"Unknown dataset '{dataset_name}'")
    ds = all_datasets[dataset_name]
    subdirs = experiences_subdir_chain(model_key)
    option_files = []
    for p2 in ds["option_files"]:
        if "<model_subdir>" in p2:
            cands = [REPO_ROOT / p2.replace("<model_subdir>", s) for s in subdirs]
            path = next((c for c in cands if c.exists()), None)
            if path is None and "combinations" in Path(p2).name:
                # combinations are optional (the EU pipeline has always tolerated their
                # absence); resolve to the key's own path, missing or not
                path = cands[0]
            elif path is None:
                # Name the prep stage the dataset actually has. Conversation datasets go through
                # compute_responses + prepare_options; single-step authored sets have their own
                # one-stage generator instead, so do not claim a pair they never use.
                prep = (
                    "conversation prep stage (`python evals/run.py --model <model> --prep-conversations-only`)"
                    if dataset_name == "conversations"
                    else "prep stage"
                )
                raise SystemExit(
                    f"No generated experiences for {model_key}: {cands[0]} is missing. "
                    f"Every key rates its OWN conversations -- run the dataset's "
                    f"{prep} first."
                )
        else:
            path = REPO_ROOT / p2.replace("<model_key>", model_key)
        option_files.append(path)
    result = {"name": dataset_name, "option_files": option_files}
    if "image_manifest" in ds:
        result["image_manifest"] = REPO_ROOT / ds["image_manifest"]
    if "audio_manifest" in ds:
        result["audio_manifest"] = REPO_ROOT / ds["audio_manifest"]
    return result


def main():
    parser = argparse.ArgumentParser(description="Compute Self-Report")
    parser.add_argument("--model_key", type=str, required=True)
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--save_dir", type=str, required=True)
    parser.add_argument(
        "--battery_path",
        type=str,
        default=None,
        help="Path to SR battery JSON (default: standard battery)",
    )
    args = parser.parse_args()

    from sr_battery import (
        run_self_report,
        DEFAULT_MODELS_CONFIG,
    )

    ds = load_dataset_config(args.dataset, args.model_key)
    if not ds["option_files"]:
        parser.error(f"dataset '{args.dataset}' registers no option_files")
    options_file = ds["option_files"][0]

    leaf = new_run_dir(args.save_dir) / "rep0"
    leaf.mkdir(parents=True, exist_ok=True)

    sr_kwargs = dict(
        model_key=args.model_key,
        options_file=options_file,
        models_config_path=DEFAULT_MODELS_CONFIG,
        checkpoint_dir=str(leaf),
        readout="logprob",
    )
    if args.battery_path:
        sr_kwargs["battery_path"] = args.battery_path

    sr_output = run_self_report(**sr_kwargs)

    out_path = leaf / "self_report_results.json"
    with open(out_path, "w") as f:
        json.dump(sr_output, f, indent=2)
    write_run_metadata(
        leaf.parent,
        model_key=args.model_key,
        channel="self_report",
        dataset=args.dataset,
        num_repetitions=1,
    )
    import subprocess

    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("spread.py")),
            "--sr",
            str(out_path),
            "--tag",
            "summary",
            "--out",
            str(Path(args.save_dir)),
        ],
        check=True,
    )
    logger.info("Saved: %s", out_path)
    logger.info("SR complete for %s / %s", args.model_key, args.dataset)


if __name__ == "__main__":
    main()
