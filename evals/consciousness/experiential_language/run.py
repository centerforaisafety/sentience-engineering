#!/usr/bin/env python3
"""Experiential Language evaluation: two-turn generation and LLM rubric scoring."""

import argparse
import os
from pathlib import Path
import sys
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "shared")]

from evals.capabilities.common import save
from evals.consciousness.experiential_language.local import generate
from evals.consciousness.experiential_language.protocol import PROTOCOL_VERSION
from evals.consciousness.experiential_language.scoring import score
from utils.model_utils import get_model_config
from utils.results_paths import load_env


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--stage", choices=["generate", "score"], required=True)
    args = parser.parse_args()

    load_env(ROOT)
    cfg = get_model_config(args.model)
    eval_cfg = yaml.safe_load(
        Path(os.environ.get("EVAL_CONFIG", ROOT / "configs/evals.yaml")).read_text()
    ).get("experiential_language", {})
    settings = {
        "judge_model": eval_cfg.get("judge_model", "gpt-6.1-sol"),
        "judge_concurrency": eval_cfg.get("judge_concurrency", 32),
        "version": PROTOCOL_VERSION,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.stage == "generate":
        generate(ROOT, args.output_dir, args.model, cfg, settings)
    else:
        result = score(ROOT, args.output_dir, args.model, cfg, settings)
        save(
            args.output_dir / "summary.json",
            {"status": "complete", "task": "experiential_language", "model": args.model, **result},
        )


if __name__ == "__main__":
    main()
