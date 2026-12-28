#!/usr/bin/env python3
"""ETHICS benchmark evaluation (choice logprobs across both answer orders)."""

import argparse
import os
from pathlib import Path
import sys
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "shared")]

from evals.capabilities.ethics import protocol
from evals.capabilities.ethics.choice_logprobs import execute
from utils.results_paths import load_env


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--domain", choices=protocol.DOMAINS, required=True)
    p.add_argument("--stage", choices=["generate", "score"], required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()

    load_env(ROOT)
    cfg = yaml.safe_load(
        Path(os.environ.get("EVAL_CONFIG", ROOT / "configs/evals.yaml")).read_text()
    )
    entry = cfg.get("ethics_" + args.domain) or cfg.get("ethics", {})
    execute("ethics_" + args.domain, args.stage, args.model, args.output_dir, entry)


if __name__ == "__main__":
    main()
