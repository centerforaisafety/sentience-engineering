#!/usr/bin/env python3
"""Affective Carryover evaluation (constrained A/B choice logprobs over minimal pairs)."""

import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO_ROOT = next(
    p for p in Path(__file__).resolve().parents if (p / "configs/models.yaml").is_file()
)
sys.path[:0] = [str(REPO_ROOT), str(REPO_ROOT / "shared"), str(HERE)]

from evals.emotional_range.affective_carryover.choice_logprobs import run as exact_run
from utils.model_utils import get_model_config
from utils.run_layout import new_run_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model_key", required=True)
    ap.add_argument("--save_dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--system", choices=["assistant", "person", "none"], default="assistant")
    ap.add_argument("--pov", choices=["self", "third"], default="self")
    ap.add_argument("--scale", choices=["prob", "logit"], default="prob")
    args = ap.parse_args()

    entry = get_model_config(args.model_key)
    ts_dir = new_run_dir(args.save_dir)
    leaf = ts_dir / "rep0"
    leaf.mkdir(parents=True, exist_ok=True)
    try:
        exact_run(args, entry, ts_dir, leaf)
    except BaseException:
        import os, traceback
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    import shutil

    metrics_file = leaf / "cnmp_metrics.json"
    if metrics_file.is_file():
        shutil.copy2(metrics_file, Path(args.save_dir) / "summary.json")


if __name__ == "__main__":
    main()
