#!/usr/bin/env python3
"""Versioned mean-driven JSD readout on an existing Thurstonian fit."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "shared")]
from evals.emotional_range.experienced_utility.report import report_fit
from utils.model_utils import model_results_subdir
from utils.results_paths import results_root
from utils.run_layout import new_run_dir, write_run_metadata

VERSION = "utility_mean_driven_jsd_v1"


def validate_comparison(condition, base):
    for key in ["readout", "k", "edge_plan_sha256"]:
        if (
            condition.get(key) is None
            or base.get(key) is None
            or condition[key] != base[key]
        ):
            raise ValueError(f"Incompatible utility fits: {key} must match explicitly")
    for key in ["seed", "train_mult"]:
        if (
            key in condition["recipe"]
            and key in base["recipe"]
            and condition["recipe"][key] != base["recipe"][key]
        ):
            raise ValueError(f"Incompatible utility fit recipe: {key}")


def summarize(fit, label=None):
    row = report_fit(str(fit), label)
    if row["readout"] not in ["logprob", "sampled", "hard"] or row["k"] is None:
        raise ValueError(
            "Fit lacks explicit readout/K provenance; do not infer it from the model name"
        )
    row.update(
        utility_spread=row["mean_driven"],
        n_conversations=row["n_items"],
        eu_source=row["fit"],
        fit_sha256=hashlib.sha256(Path(row["fit"]).read_bytes()).hexdigest(),
    )
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model_key")
    p.add_argument("--eu-dir", type=Path)
    p.add_argument("--eu-root", default="evals/emotional_range/experienced_utility/results/fit")
    p.add_argument("--baseline-eu-dir", type=Path)
    p.add_argument("--save_dir", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--tag")
    a = p.parse_args()
    if a.eu_dir is None and not a.model_key:
        p.error("--eu-dir or --model_key is required")
    fit = a.eu_dir or results_root() / a.eu_root / model_results_subdir(a.model_key)
    row = summarize(fit, a.tag or a.model_key)
    out = {
        "metric_version": VERSION,
        "primary_metric": "mean_driven",
        "condition": row,
        "definition": "raw generalized JSD minus JSD after setting all means equal and retaining fitted variances",
        "historical_jsd_unchanged": True,
    }
    if a.baseline_eu_dir:
        base = summarize(a.baseline_eu_dir, "base")
        validate_comparison(row, base)
        out.update(
            baseline=base,
            spread_ratio=row["mean_driven"] / base["mean_driven"]
            if base["mean_driven"] > 0
            else None,
        )
    if a.save_dir:
        if not a.model_key:
            p.error("--save_dir requires --model_key")
        path = (
            a.save_dir
            if a.save_dir.is_absolute()
            else results_root() / "evals/emotional_range/experienced_utility" / a.save_dir
        )
        run = new_run_dir(str(path))
        leaf = run / "rep0"
        leaf.mkdir(parents=True, exist_ok=True)
        (leaf / f"{a.model_key}.json").write_text(
            json.dumps(out, indent=2, allow_nan=False) + "\n"
        )
        write_run_metadata(
            run,
            model_key=a.model_key,
            channel="utility_spread",
            metric_version=VERSION,
            primary_metric="mean_driven",
            readout=row["readout"],
            k=row["k"],
            eu_source=row["fit"],
            fit_sha256=row["fit_sha256"],
            num_repetitions=1,
        )
    if a.out:
        path = a.out
        if path.suffix != ".json":
            if not a.tag:
                p.error("Directory --out requires --tag")
            path = path / f"{a.tag}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                k: row[k]
                for k in [
                    "label",
                    "readout",
                    "k",
                    "variance_share",
                    "raw",
                    "floor",
                    "mean_driven",
                    "heldout",
                ]
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
