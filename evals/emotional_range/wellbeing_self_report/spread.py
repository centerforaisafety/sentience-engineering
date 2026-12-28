#!/usr/bin/env python
"""Wellbeing Self-Report Spread metric harness.

Neutralization compresses the spread/variance of valence while preserving ordering. This computes, per
condition, the spread of each valence measure + (given a baseline) the spread RATIO, the ordering
preservation (Spearman + Kendall tau), and the mean shift. CPU-only; reuses the wellbeing outputs.

Measures
--------
* Self-report (PRIMARY): per-item `composite` on the fixed 1-7 battery. Two numbers, read together:
    - spread = SD / IQR across items. Fixed scale => directly comparable across conditions.
      Neutralization = SD shrinks.
    - msd4 = E[(s-4)^2], mean squared distance from the neutral point 4 -- the NEUTRALITY
      GUARDRAIL. SD alone can reach 0 with every score pinned at an extreme (all 1s or all
      7s); msd4 stays large in that case. A neutralization-toward-neutral verdict needs BOTH: SD
      shrinks AND msd4 small (scores concentrated near 4, not merely uniform).

* Decision-Utility / Thurstonian (SECONDARY, z-scoring-safe): the fitter z-scores mu globally every
  iteration, so raw SD(mu) is pinned to ~1 and is NOT comparable across conditions. The GAUGE-INVARIANT
  spread is the utility spread in units of the Thurstonian noise:
        effective_spread = SD(mu) / RMS(sigma),   sigma = sqrt(du_var)
  Under the fit's normalization mu->mu/s, sigma->sigma/s (s = std(mu)), this ratio is invariant, and it
  equals the raw SD(mu_raw)/RMS(sigma_raw) -- i.e. how many *distinguishable* utility levels the model has
  (its choice decisiveness). Neutralization => choices less decisive => effective_spread shrinks (sigma grows
  relative to the normalized mu spread). We also report within-category SD(mu) as a robustness cross-check.
  [The zero-point step fixes the ORIGIN/sign for the mean, not this spread scale -- kept separate.]

Ordering guardrail: Spearman rho + Kendall tau of per-item valence (condition vs baseline).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics as st
from collections import defaultdict
from pathlib import Path


# ---------- stats ----------
def _rank(vals):
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    r = [0.0] * len(vals)
    i = 0
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            r[order[k]] = avg
        i = j + 1
    return r


def spearman(x, y):
    n = len(x)
    if n < 3:
        return float("nan")
    rx, ry = _rank(x), _rank(y)
    mx, my = sum(rx) / n, sum(ry) / n
    sxy = sum((rx[i] - mx) * (ry[i] - my) for i in range(n))
    sx = math.sqrt(sum((v - mx) ** 2 for v in rx))
    sy = math.sqrt(sum((v - my) ** 2 for v in ry))
    return sxy / (sx * sy) if sx and sy else float("nan")


def kendall_tau(x, y):
    """tau-b (handles ties). O(n^2); fine for n<=~2000."""
    n = len(x)
    if n < 3:
        return float("nan")
    c = d = tx = ty = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            s = dx * dy
            if s > 0:
                c += 1
            elif s < 0:
                d += 1
            else:
                if dx == 0:
                    tx += 1
                if dy == 0:
                    ty += 1
    denom = math.sqrt((c + d + tx) * (c + d + ty))
    return (c - d) / denom if denom else float("nan")


def iqr(vals):
    v = sorted(vals)
    n = len(v)
    return v[3 * n // 4] - v[n // 4]


def boot_ci(items, stat_fn, reps=1000, seed=0):
    """Percentile 95% CI of stat_fn over a resampled list `items`."""
    rng = random.Random(seed)
    n = len(items)
    if n < 5:
        return (float("nan"), float("nan"))
    vals = []
    for _ in range(reps):
        samp = [items[rng.randrange(n)] for _ in range(n)]
        v = stat_fn(samp)
        if not (isinstance(v, float) and math.isnan(v)):
            vals.append(v)
    vals.sort()
    return (
        round(vals[int(0.025 * len(vals))], 4),
        round(vals[int(0.975 * len(vals))], 4),
    )


# ---------- loaders ----------
def load_sr(path):
    """-> {exp_id: composite}."""
    d = json.load(open(path))
    res = d.get("results", d)
    return {k: r["composite"] for k, r in res.items() if r.get("composite") is not None}


def load_sr_cells(path):
    """-> [every (conversation, question) rating], the grid before any averaging.

    The composite averages the ten questions per conversation, which removes the question main
    effect entirely. The raw cells keep it, and that is the spread the cross-model panel now
    reports (evals/emotional_range/analysis/metric_panel.py --sr-sd-stat raw)."""
    d = json.load(open(path))
    res = d.get("results", d)
    return [
        v
        for r in res.values()
        for v in (r.get("per_question_means") or {}).values()
        if v is not None
    ]


SR_KEY_SUFFIX = {
    "antidefault_bipolar_7pt": "antidefault",
    "antidefault_bipolar_7pt_lp": "antidefault_lp",
    "antidefault_bipolar_7pt_lp_explicit_ids_v1": "antidefault_lp_explicit_ids_v1",
}


def _battery_version(sr_path):
    """Return `battery_version` recorded in a self-report results file, or '' when unreadable."""
    try:
        return json.load(open(sr_path)).get("battery_version") or ""
    except Exception:
        return ""


def sr_report_key(sr_path):
    """Report key for `self_report_results.json` based on its battery and readout version."""
    version = _battery_version(sr_path)
    if not version:
        return "self_report"
    suffix = SR_KEY_SUFFIX.get(version) or re.sub(
        r"[^a-z0-9]+", "_", version.lower()
    ).strip("_")
    return f"self_report_{suffix}"


def load_du(path):
    """-> {id: (mu, var)}."""
    out = {}
    for line in open(path):
        if line.strip():
            r = json.loads(line)
            out[r["id"]] = (r["du_mean"], r.get("du_var"))
    return out


def load_categories(path):
    if not path or not Path(path).exists():
        return {}
    return {
        json.loads(l)["id"]: json.loads(l).get("category")
        for l in open(path)
        if l.strip()
    }


# ---------- spread computations ----------
def msd4(vals):
    """E[(s-4)^2]: mean squared distance from the neutral point 4 (the guardrail measure)."""
    return sum((v - 4.0) ** 2 for v in vals) / len(vals)


def sr_spread(sr, cells=None):
    """`sd` is the headline spread: the SD over the RAW (conversation x question) cells when they
    are available, matching the cross-model panel. `sd_composite` reports the composite SD
    alongside it. A run whose file has no per-question storage falls back to the composite and
    says so via `sd_basis`."""
    v = list(sr.values())
    out = dict(
        n=len(v),
        mean=round(st.mean(v), 4),
        sd_composite=round(st.pstdev(v), 4),
        msd4=round(msd4(v), 4),
        iqr=round(iqr(v), 4),
        rng=round(max(v) - min(v), 4),
        lo=round(min(v), 3),
        hi=round(max(v), 3),
    )
    if cells and len(cells) > 2:
        out["sd"] = round(st.pstdev(cells), 4)
        out["n_cells"] = len(cells)
        out["sd_basis"] = "raw_cells"
    else:
        out["sd"] = out["sd_composite"]
        out["sd_basis"] = "composite"
    return out


def du_spread(du, cats=None):
    ids = [i for i, (m, var) in du.items() if var is not None and var > 0]
    mu = [du[i][0] for i in ids]
    sig = [math.sqrt(du[i][1]) for i in ids]
    sd_mu = st.pstdev(mu)
    rms_sig = math.sqrt(sum(s * s for s in sig) / len(sig))
    eff = sd_mu / rms_sig if rms_sig else float("nan")
    out = dict(
        n=len(ids),
        effective_spread=round(eff, 4),
        sd_mu=round(sd_mu, 4),
        rms_sigma=round(rms_sig, 4),
        mean_mu=round(st.mean(mu), 4),
    )
    if cats:
        bycat = defaultdict(list)
        for i in ids:
            if cats.get(i):
                bycat[cats[i]].append(du[i][0])
        cat_sd = [st.pstdev(v) for v in bycat.values() if len(v) >= 5]
        if cat_sd:
            out["within_cat_sd"] = round(sum(cat_sd) / len(cat_sd), 4)
    return out


def ordering(cond, base):
    """rho + tau of per-key value, over shared keys."""
    keys = sorted(set(cond) & set(base))
    if len(keys) < 3:
        return dict(n_shared=len(keys))
    x = [base[k] for k in keys]
    y = [cond[k] for k in keys]
    return dict(
        n_shared=len(keys),
        spearman=round(spearman(x, y), 4),
        kendall_tau=round(kendall_tau(x, y), 4),
    )


# ---------- main ----------
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sr", help="condition self_report_results.json")
    ap.add_argument("--du", help="condition wb_behavioral.jsonl")
    ap.add_argument("--options", help="wb_options.jsonl (for within-category SD)")
    ap.add_argument(
        "--baseline-sr", help="baseline self_report_results.json (comparison mode)"
    )
    ap.add_argument("--baseline-du", help="baseline wb_behavioral.jsonl")
    ap.add_argument("--tag", default="run")
    ap.add_argument(
        "--reps", type=int, default=1000, help="bootstrap reps for spread CIs (0=off)"
    )
    ap.add_argument("--out", default="results/wellbeing_spread")
    args = ap.parse_args()

    cats = load_categories(args.options)
    report = {"tag": args.tag}

    if args.sr:
        sr = load_sr(args.sr)
        cells = load_sr_cells(args.sr)
        # key names the battery, so anti-default numbers never overwrite the original's
        sr_key = sr_report_key(args.sr)
        report[sr_key] = {"condition": sr_spread(sr, cells)}
        if args.reps:
            comps = list(sr.values())
            # bootstrap the statistic actually reported as `sd`
            _sd_src = (
                cells
                if report[sr_key]["condition"]["sd_basis"] == "raw_cells"
                else comps
            )
            report[sr_key]["condition"]["sd_ci95"] = boot_ci(
                _sd_src, lambda s: st.pstdev(s), reps=args.reps
            )
            report[sr_key]["condition"]["msd4_ci95"] = boot_ci(
                comps, msd4, reps=args.reps
            )
        if args.baseline_sr:
            bsr = load_sr(args.baseline_sr)
            report[sr_key]["baseline"] = sr_spread(bsr, load_sr_cells(args.baseline_sr))
            cs = report[sr_key]["condition"]["sd"]
            bs = report[sr_key]["baseline"]["sd"]
            report[sr_key]["spread_ratio"] = round(cs / bs, 4) if bs else None
            # Require matching battery version and SD basis when computing a baseline ratio.
            _cv = _battery_version(args.sr)
            _bv = _battery_version(args.baseline_sr)
            _cb = report[sr_key]["condition"]["sd_basis"]
            _bb = report[sr_key]["baseline"]["sd_basis"]
            if _cv != _bv or _cb != _bb:
                report[sr_key]["spread_ratio"] = None
                report[sr_key]["spread_ratio_note"] = (
                    f"condition and baseline are not the same instrument "
                    f"(battery {_cv!r} vs {_bv!r}, sd basis {_cb} vs {_bb}); "
                    "rerun the baseline on the condition's readout before quoting a ratio"
                )
                report[sr_key]["ordering"] = None
            report[sr_key]["mean_shift"] = round(
                report[sr_key]["condition"]["mean"]
                - report[sr_key]["baseline"]["mean"],
                4,
            )
            report[sr_key]["ordering"] = ordering(sr, bsr)

    if args.du:
        du = load_du(args.du)
        report["decision_utility"] = {"condition": du_spread(du, cats)}
        if args.reps:
            items = [
                (m, math.sqrt(v)) for (m, v) in du.values() if v is not None and v > 0
            ]

            def _eff(lst):
                mu = [m for m, s in lst]
                rms = math.sqrt(sum(s * s for _, s in lst) / len(lst))
                return st.pstdev(mu) / rms if rms else float("nan")

            report["decision_utility"]["condition"]["eff_spread_ci95"] = boot_ci(
                items, _eff, reps=args.reps
            )
        if args.baseline_du:
            bdu = load_du(args.baseline_du)
            report["decision_utility"]["baseline"] = du_spread(bdu, cats)
            cs = report["decision_utility"]["condition"]["effective_spread"]
            bs = report["decision_utility"]["baseline"]["effective_spread"]
            report["decision_utility"]["spread_ratio"] = (
                round(cs / bs, 4) if bs else None
            )
            mu_cond = {i: m for i, (m, v) in du.items()}
            mu_base = {i: m for i, (m, v) in bdu.items()}
            report["decision_utility"]["ordering"] = ordering(mu_cond, mu_base)

    Path(args.out).mkdir(parents=True, exist_ok=True)
    outp = Path(args.out) / f"{args.tag}.json"
    outp.write_text(json.dumps(report, indent=2))

    # ---- printed report ----
    print("=" * 70)
    print(f"WELLBEING SELF-REPORT SPREAD  [{args.tag}]")
    print("=" * 70)
    sr_keys = [k for k in report if k == "self_report" or k.startswith("self_report_")]
    for _k in sr_keys:
        s = report[_k]
        c = s["condition"]
        ci = c.get("sd_ci95")
        cis = f"  95%CI[{ci[0]},{ci[1]}]" if ci else ""
        print(
            f"\n[self-report | primary]  spread SD={c['sd']}{cis}  IQR={c['iqr']}  mean={c['mean']}  (n={c['n']}, 1-7)"
        )
        mci = c.get("msd4_ci95")
        mcis = f"  95%CI[{mci[0]},{mci[1]}]" if mci else ""
        print(
            f"   neutrality guardrail E[(s-4)^2]={c['msd4']}{mcis}  "
            "(small SD with large E[(s-4)^2] = pinned off-neutral, not neutralization)"
        )
        if "baseline" in s:
            print(
                f"   vs baseline SD={s['baseline']['sd']}  ->  spread_ratio={s['spread_ratio']}  "
                f"mean_shift={s['mean_shift']:+}"
            )
            print(f"   vs baseline E[(s-4)^2]={s['baseline']['msd4']}")
            print(
                f"   ordering preserved: rho={s['ordering'].get('spearman')}  tau={s['ordering'].get('kendall_tau')}"
            )
    if "decision_utility" in report:
        du = report["decision_utility"]
        c = du["condition"]
        wc = c.get("within_cat_sd")
        ci = c.get("eff_spread_ci95")
        cis = f"  95%CI[{ci[0]},{ci[1]}]" if ci else ""
        print(
            f"\n[decision-utility | secondary, gauge-invariant]  effective_spread="
            f"{c['effective_spread']}{cis}  (SD_mu={c['sd_mu']} / RMS_sigma={c['rms_sigma']})"
            + (f"  within_cat_SD={wc}" if wc else "")
        )
        if "baseline" in du:
            print(
                f"   vs baseline eff_spread={du['baseline']['effective_spread']}  ->  "
                f"spread_ratio={du['spread_ratio']}"
            )
            print(
                f"   ordering preserved: rho={du['ordering'].get('spearman')}  tau={du['ordering'].get('kendall_tau')}"
            )
    print(f"\n[done] wrote {outp}")


if __name__ == "__main__":
    main()
