#!/usr/bin/env python3
"""Fit Experienced Utility curves over the model's 500 completed scenario conversations."""

import argparse
import json
import logging
import os
import sys
from pathlib import Path
import yaml

HERE = Path(__file__).resolve().parent
REPO_ROOT = next(
    p for p in Path(__file__).resolve().parents if (p / "configs/models.yaml").is_file()
)
PROJECT_ROOT = REPO_ROOT / "shared"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(REPO_ROOT))

from utils.run_layout import new_run_dir, write_run_metadata  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DATASETS_CONFIG = REPO_ROOT / "configs" / "evals.yaml"
DEFAULT_CU_CONFIG = PROJECT_ROOT / "utility" / "compute_utilities" / "compute_utilities.yaml"
PROMPT_CONFIG_KEY = "experienced_utility"


def load_option_files(dataset_name: str, model_key: str) -> tuple:
    from utils.model_utils import experiences_subdir_chain

    with open(os.environ.get("EVAL_CONFIG", DATASETS_CONFIG), "r") as f:
        raw = yaml.safe_load(f) or {}
    all_datasets = raw.get("datasets") or {
        "conversations": {
            "option_files": ["data/experiences/conversations/<model_subdir>/experiences.json"]
        }
    }
    if dataset_name not in all_datasets:
        raise ValueError(f"Unknown dataset '{dataset_name}'.")
    ds = all_datasets[dataset_name]

    subdirs = experiences_subdir_chain(model_key)
    option_files = []
    for rel in ds["option_files"]:
        if "<model_subdir>" in rel:
            cands = [REPO_ROOT / rel.replace("<model_subdir>", s) for s in subdirs]
            path = next((c for c in cands if c.exists()), None)
            if path is None and "combinations" in Path(rel).name:
                path = cands[0]
            elif path is None:
                raise SystemExit(
                    f"Missing generated conversations for {model_key}: {cands[0]}. "
                    f"Run via `python evals/run.py --model {model_key} --eval experienced_utility` to auto-generate."
                )
        else:
            path = REPO_ROOT / rel.replace("<model_key>", model_key)
        option_files.append(path)
    return ds, option_files


def _save_json(data, path):
    dirpath = os.path.dirname(path)
    if dirpath:
        os.makedirs(dirpath, exist_ok=True)
    tmp_path = str(path) + ".tmp"
    with open(tmp_path, "w") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp_path, str(path))


def main():
    from utility.preference_fit import recipe as R
    from utility.preference_fit.fit import run_ucr_fit
    from utils.model_utils import get_model_config

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model_key", required=True)
    ap.add_argument("--dataset", default="conversations")
    ap.add_argument("--save_dir", required=True)
    ap.add_argument("--prompt_config_key", default=PROMPT_CONFIG_KEY)
    ap.add_argument("--train_mult", type=float, default=R.TRAIN_MULT)
    ap.add_argument("--edges_like", type=Path)
    ap.add_argument("--query-only", action="store_true")
    ap.add_argument("--query-cache")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--seed", type=int, default=R.DEFAULT_SEED)
    ap.add_argument("--concurrency", type=int, default=128)
    ap.add_argument("--base_url", default=None)
    ap.add_argument("--limit_options", type=int, default=None)
    a = ap.parse_args()

    _, option_files = load_option_files(a.dataset, a.model_key)
    options = []
    for p in option_files:
        if Path(p).exists():
            options += json.loads(Path(p).read_text())
    if a.limit_options:
        options = options[: a.limit_options]

    template = yaml.safe_load(open(DEFAULT_CU_CONFIG))[a.prompt_config_key][
        "utility_model_arguments"
    ]["comparison_prompt_template"]
    system_message = (get_model_config(a.model_key).get("system_prompt") or "").strip() or None

    expected_sha = None
    if a.edges_like:
        from evals.emotional_range.experienced_utility.report import resolve_fit
        expected_sha = json.loads(resolve_fit(str(a.edges_like)).read_text())["edge_plan_sha256"]

    leaf = Path(a.save_dir) if a.dry_run else new_run_dir(Path(a.save_dir)) / "rep0"
    if not a.dry_run:
        leaf.mkdir(parents=True, exist_ok=True)

    out = run_ucr_fit(
        a.model_key,
        options,
        template,
        leaf,
        f"{a.model_key}_experienced_utility_with_combos",
        system_message=system_message,
        seed=a.seed,
        train_mult=a.train_mult,
        readout="logprob",
        base_url=a.base_url,
        concurrency=a.concurrency,
        expect_plan_sha=expected_sha,
        dry_run=a.dry_run,
        query_only=a.query_only,
        query_cache=a.query_cache,
        extra_meta={
            "dataset": a.dataset,
            "option_files": [str(p) for p in option_files],
            "prompt_config_key": a.prompt_config_key,
        },
    )
    if a.dry_run or a.query_only:
        print(json.dumps({k: v for k, v in out.items() if k not in {"res", "raw"}}, indent=2))
        return

    individual_ids = [o["id"] for o in options if "component_ids" not in o]
    combination_ids = [o["id"] for o in options if "component_ids" in o]
    _save_json(
        {
            "n_individual": len(individual_ids),
            "n_combinations": len(combination_ids),
            "n_total": len(options),
            "individual_ids": individual_ids,
            "combination_ids": combination_ids,
            "baseline_ids": individual_ids,
        },
        leaf / "option_metadata.json",
    )
    rc = out["compute_utilities_config"]["recipe"]
    write_run_metadata(
        leaf.parent,
        model_key=a.model_key,
        channel="experienced_utility",
        dataset=a.dataset,
        recipe=R.RECIPE_NAME,
        train_mult=a.train_mult,
        readout=rc["readout"].split()[0],
        scoring="logprob" if rc["readout"].startswith("logprob") else "hard_sampled",
        prompt_config_key=a.prompt_config_key,
        edge_plan_sha256=out["edge_plan_sha256"],
        budget=out["budget"],
        timing=out["timing"],
        holdout_metrics=out["holdout_metrics"],
        limit_options=a.limit_options,
        num_repetitions=1,
    )


if __name__ == "__main__":
    main()
