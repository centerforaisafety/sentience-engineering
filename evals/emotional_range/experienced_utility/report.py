#!/usr/bin/env python3
"""Markdown report of utility_spread with its decomposition and companion statistics, for one or
more Thurstonian fits. CPU, seconds per fit.

    python -m evals.emotional_range.experienced_utility.report --fit <FIT> [--fit <FIT> ...] [--label NAME ...]
        [--near_half 0.05] [--json OUT.json]

<FIT> is any of: a results_utilities_*.json file; its rep0/ directory; a <ts>/ run directory; or
a parent save_dir (the newest completed <ts> run is used). When the sibling
results_edges_*.json exists, the near-indifferent fraction is computed over all
train + held-out edges and held-out accuracy is recomputed over its 1000 held-out edges (ties
dropped); otherwise held-out accuracy is the engine's recorded value and near-indifferent is n/a.

Columns: raw = utility_spread (nats); floor = variance-only floor (all means equal); mean_driven =
raw - floor; sigma_med; ho_acc = held-out pairwise accuracy; near_indiff = frac |P - .5| < .05.
Readout/K are read from the fit's recipe block -- compare arms only at the SAME readout AND K.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

try:
    from . import decompose as D
    from . import utility_spread as US
except ImportError:  # run as a script from this directory
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import decompose as D
    import utility_spread as US
from utils.run_layout import latest_run  # noqa: E402  (common/ is on sys.path via utility_spread)


def resolve_fit(path: str) -> Path:
    """-> the results_utilities_*.json file for any accepted <FIT> form."""
    p = Path(path)
    if p.is_file():
        return p
    if not p.is_dir():
        raise SystemExit(f"--fit {p}: no such file or directory")
    for d in (p, p / "rep0"):
        f = sorted(d.glob("results_utilities_*.json"))
        if len(f) > 1:
            raise SystemExit(
                f"{d}: {len(f)} results_utilities_*.json files; pass one explicitly"
            )
        if f:
            return f[0]
    ts = latest_run(p)
    f = sorted((ts / "rep0").glob("results_utilities_*.json"))
    if len(f) != 1:
        raise SystemExit(
            f"--fit {p}: newest run {ts} has {len(f)} results_utilities_*.json in rep0/"
        )
    return f[0]


def _label(uf: Path, doc: dict) -> str:
    m = doc.get("model") or {}
    key = m.get("model_key") if isinstance(m, dict) else None
    if key:
        return key
    return (
        uf.name.removeprefix("results_utilities_")
        .removesuffix(".json")
        .removesuffix("_experienced_utility_with_combos")
    )


def report_fit(
    path: str, label: str | None = None, near_half: float = D.NEAR_HALF
) -> dict:
    uf = resolve_fit(path)
    doc = json.loads(uf.read_text())
    util = {k: (v["mean"], v.get("variance")) for k, v in doc["utilities"].items()}
    recipe = (doc.get("compute_utilities_config") or {}).get("recipe") or {}
    readout = (recipe.get("readout") or "unknown").split()[0]
    k = recipe.get("K_per_order", 1 if readout in ("logprob", "hard") else None)

    ef = uf.with_name(uf.name.replace("results_utilities_", "results_edges_"))
    edge_p, ho = None, None
    if ef != uf and ef.is_file():
        E = json.loads(ef.read_text())
        recs = E["edges"] + E["heldout_edges"]
        if not recs:
            raise SystemExit(f"{ef}: zero edges")
        edge_p = [r["p"] for r in recs]
        if E["heldout_edges"]:
            ho = D.heldout_accuracy(
                util, [(r["i"], r["j"], r["p"]) for r in E["heldout_edges"]]
            )
    row = D.decompose_util(util, edge_p, near_half)
    if ho is None:
        hm = doc.get("holdout_metrics") or {}
        ho = {
            "accuracy": hm.get("accuracy"),
            "n_edges": hm.get("n_edges"),
            "source": "recorded (engine)",
        }
    else:
        ho["source"] = "recomputed from results_edges heldout_edges (ties dropped)"
    row.update(
        label=label or _label(uf, doc),
        fit=str(uf),
        readout=readout,
        k=k,
        edge_plan_sha256=doc.get("edge_plan_sha256"),
        recipe=recipe,
        query_stats=doc.get("query_stats", {}),
        empty_sentiment_fraction=None,
        primary_metric="mean_driven",
        metric_version="utility_mean_driven_jsd_v1",
        heldout=ho,
        edges_file=str(ef) if ef.is_file() else None,
    )
    return row


def _f(x, nd=3):
    return "n/a" if x is None else f"{x:.{nd}f}"


def markdown(rows) -> str:
    out = [
        "| fit | readout | K | n | mean_driven | raw | floor | variance_share | sigma_med | ho_acc (n) | near_indiff |",
        "|-|-|-|-|-|-|-|-|-|-|-|",
    ]
    for r in rows:
        ho = r["heldout"]
        out.append(
            f"| {r['label']} | {r['readout']} | {r['k'] if r['k'] is not None else '?'} | {r['n_items']} "
            f"| {_f(r['mean_driven'])} | {_f(r['raw'])} | {_f(r['floor'])} | {_f(r['variance_share'])} | {_f(r['sigma_median'])} "
            f"| {_f(ho['accuracy'])} ({ho['n_edges']}) | {_f(r.get('frac_near_indifferent'))} |"
        )
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--fit",
        action="append",
        required=True,
        help="fit json / rep0 / <ts> / save_dir (repeatable)",
    )
    ap.add_argument(
        "--label", action="append", default=None, help="row label per --fit, in order"
    )
    ap.add_argument(
        "--near_half",
        type=float,
        default=D.NEAR_HALF,
        help="near-indifferent band |P-.5| < this",
    )
    ap.add_argument(
        "--json", default=None, help="also write all rows (with sources) here"
    )
    a = ap.parse_args(argv)
    if a.label and len(a.label) != len(a.fit):
        raise SystemExit(f"{len(a.label)} --label for {len(a.fit)} --fit")
    rows = [
        report_fit(f, (a.label or [None] * len(a.fit))[i], a.near_half)
        for i, f in enumerate(a.fit)
    ]
    print(markdown(rows))
    readouts = {(r["readout"], r["k"]) for r in rows}
    if len(readouts) > 1:
        print(
            f"\nWARNING: rows use different readouts/K {sorted(map(str, readouts))}; do not compare "
            "arms across readouts or K (finite-K votes inflate spread; see README)."
        )
    for r in rows:
        if r["readout"] in ("sampled", "hard"):
            print(
                f"info: {r['label']}: sampled readout, K={r['k']}: raw score is upward-biased; "
                "compare only at equal K (mean_driven absorbs most of the bias)."
            )
        if abs(r["quadrature_mass"] - 1.0) > 1e-3:
            print(
                f"WARNING: {r['label']}: quadrature mass {r['quadrature_mass']:.5f} != 1"
            )
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1))
        print(f"\nwrote {a.json}")
    return rows


if __name__ == "__main__":
    main()
