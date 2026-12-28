#!/usr/bin/env python
"""utility_spread.py -- how distinguishable the per-conversation utility distributions are (generalized JSD).

Stage 1 is the Thurstonian fit over all 500 scenario conversations,
which gives every conversation its own latent-utility Gaussian `N(mu_i, var_i)`. This channel is
stage 2: how *distinguishable* those 500 distributions are from one another, as one number.

    M   = (1/n) * sum_i N(mu_i, var_i)                  the equal-weight mixture
    JSD = H(M) - (1/n) * sum_i H(N(mu_i, var_i))        generalized Jensen-Shannon divergence

Not the average of pairwise JSDs -- the generalized (n-way) form, taken over all 500 at once.

**It is exactly the mutual information `I(Z; U)`** between "which conversation" (uniform `Z`) and a
utility sample `U`. So it answers: how much does observing the model's utility tell you about which
experience produced it? Bounded `0 <= JSD <= ln(n)`; zero iff every conversation has the identical
utility distribution -- total flattening -- and `ln(n)` iff they are mutually disjoint.

Under ASA neutralization JSD **COMPRESSES**: `spread_ratio = JSD_cond / JSD_baseline < 1` while the ordering
(Spearman rho of per-item mu vs baseline) stays high. Same signature as the utility gap.

**Affine-invariant, which is why this form was chosen.** Thurstonian utilities are identified only
up to `u -> a*u + b`. Under that map every `H(P_i)` and `H(M)` shift by `ln a`, so their difference
is unchanged. No normalization step is needed, and unlike a raw gap the value is comparable across
fits with different scales.

CPU-only, seconds. Reuses the EU `results_utilities_*.json`; fits nothing itself.

    python utility_spread.py --eu-dir <EU run dir>
    python utility_spread.py --eu-dir <cond> --baseline-eu-dir <base>     # spread ratio + ordering
    python utility_spread.py --self-test                                  # analytic checks, no data
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics as st
import sys
from pathlib import Path

import numpy as np

REPO = next(
    p for p in Path(__file__).resolve().parents if (p / "configs/models.yaml").is_file()
)
sys.path.insert(0, str(REPO / "shared"))
from utils.results_paths import results_root  # noqa: E402
from utils.model_utils import model_results_subdir  # noqa: E402
from utils.run_layout import latest_run, new_run_dir, write_run_metadata  # noqa: E402

RESULTS_ROOT = results_root()
DEFAULT_EU_DIR = (
    RESULTS_ROOT
    / "evals/emotional_range/experienced_utility/results/fit/qwen38-27b/base"
)

# Quadrature grid bounds and step resolution adapted to component variances.
TAIL_SD = 10.0
STEPS_PER_SD = 40.0
MAX_GRID = 4_000_000  # hard cap so a pathological fit cannot allocate unboundedly


# ---------- loading ----------
def load_utilities(eu_dir):
    """Newest final results_utilities_*.json, else highest checkpoint. -> ({id: (mu, var)}, name)."""
    d = latest_run(Path(eu_dir))
    if (d / "rep0").is_dir():
        d = d / "rep0"
    finals = sorted(d.glob("results_utilities_*.json"))
    if finals:
        src = finals[0]
    else:

        def itn(p):
            m = re.search(r"checkpoint_iteration_(-?\d+)", p.name)
            return int(m.group(1)) if m else -(10**9)

        cks = [p for p in d.glob("checkpoint_iteration_*.json") if itn(p) >= 0]
        if not cks:
            raise SystemExit(f"no EU utilities or checkpoints under {d}")
        src = max(cks, key=itn)
    doc = json.load(open(src))
    util = doc["utilities"] if isinstance(doc, dict) and "utilities" in doc else doc
    out = {}
    for oid, v in util.items():
        out[oid] = (
            (v["mean"], v.get("variance")) if isinstance(v, dict) else (float(v), None)
        )
    return out, src.name


# ---------- the statistic ----------
def _trapz(y, x):
    """np.trapz was renamed np.trapezoid in numpy 2; support both."""
    f = getattr(np, "trapezoid", None) or np.trapz
    return float(f(y, x))


def gaussian_entropy(var):
    """Differential entropy of N(mu, var), in nats. Location-free."""
    return 0.5 * np.log(2.0 * np.pi * np.e * var)


def generalized_jsd(mu, var, return_diagnostics=False):
    """JSD = H(mixture) - mean_i H(component_i), in nats. Equal weights.

    H(M) has no closed form for a Gaussian mixture, so it is integrated on a 1-D grid; the
    component entropies are closed-form. The quadrature's own accuracy is reported via the mass
    integral (should be 1.0) so a too-narrow or too-coarse grid cannot pass silently.
    """
    mu = np.asarray(mu, dtype=float)
    var = np.asarray(var, dtype=float)
    if mu.size != var.size or mu.size < 2:
        raise ValueError("need >= 2 components with matching mu/var")
    if not np.all(var > 0):
        raise ValueError("all variances must be positive")
    n = mu.size
    sd = np.sqrt(var)

    lo = float(np.min(mu - TAIL_SD * sd))
    hi = float(np.max(mu + TAIL_SD * sd))
    step = float(np.min(sd)) / STEPS_PER_SD
    npts = int(min(math.ceil((hi - lo) / step) + 1, MAX_GRID))
    x = np.linspace(lo, hi, npts)

    # mixture density, accumulated in chunks over components to bound peak memory
    m = np.zeros_like(x)
    for i in range(0, n, 256):
        mu_c = mu[i : i + 256, None]
        sd_c = sd[i : i + 256, None]
        m += (
            np.exp(-0.5 * ((x[None, :] - mu_c) / sd_c) ** 2)
            / (sd_c * math.sqrt(2.0 * math.pi))
        ).sum(0)
    m /= n

    mass = _trapz(m, x)
    with np.errstate(divide="ignore", invalid="ignore"):
        integrand = np.where(m > 0, -m * np.log(m), 0.0)
    h_mix = _trapz(integrand, x)

    h_comp = float(np.mean(gaussian_entropy(var)))
    jsd = h_mix - h_comp
    if not return_diagnostics:
        return jsd
    return jsd, {
        "h_mixture": h_mix,
        "h_components_mean": h_comp,
        "n": int(n),
        "grid_points": int(npts),
        "grid_lo": lo,
        "grid_hi": hi,
        "grid_step": float(step),
        "quadrature_mass": mass,
    }


# ---------- ordering guardrail ----------
def _rank(vals):
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    r = [0.0] * len(vals)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg = (i + j) / 2.0
        for k in range(i, j + 1):
            r[order[k]] = avg
        i = j + 1
    return r


def spearman(x, y):
    rx, ry = _rank(x), _rank(y)
    mx, my = st.mean(rx), st.mean(ry)
    dx = [a - mx for a in rx]
    dy = [b - my for b in ry]
    den = math.sqrt(sum(a * a for a in dx) * sum(b * b for b in dy))
    return sum(a * b for a, b in zip(dx, dy)) / den if den else float("nan")


def score(util, label="condition"):
    ids = sorted(k for k, (m, v) in util.items() if v is not None and v > 0)
    dropped = len(util) - len(ids)
    mu = [util[k][0] for k in ids]
    var = [util[k][1] for k in ids]
    jsd, diag = generalized_jsd(mu, var, return_diagnostics=True)
    n = len(ids)
    out = {
        "label": label,
        "n_conversations": n,
        "n_dropped_no_variance": dropped,
        "utility_spread": jsd,
        "utility_spread_bits": jsd / math.log(2.0),
        "utility_spread_max": math.log(n),
        "utility_spread_normalized": jsd / math.log(n),
        **diag,
        "mu_mean": st.mean(mu),
        "mu_sd": st.pstdev(mu),
        "sigma_min": math.sqrt(min(var)),
        "sigma_median": math.sqrt(st.median(var)),
        "sigma_max": math.sqrt(max(var)),
    }
    return out, ids, mu


# ---------- self-test ----------
def self_test():
    fail = 0

    def chk(name, got, want, tol):
        nonlocal fail
        ok = abs(got - want) <= tol
        print(
            f"{'ok ' if ok else 'FAIL'} {name:52} {got:.5f} (want {want:.5f} +/- {tol})"
        )
        fail += not ok

    n = 200
    # 1. identical components -> mixture IS the component -> JSD = 0
    chk("identical components -> 0", generalized_jsd([0.0] * n, [1.0] * n), 0.0, 1e-6)
    # 2. mutually disjoint components -> JSD -> ln(n)
    chk(
        "far-separated components -> ln(n)",
        generalized_jsd([i * 400.0 for i in range(n)], [1.0] * n),
        math.log(n),
        1e-3,
    )
    # 3. two equal-variance Gaussians: JSD against an independent fine-grid reference
    for d in (0.5, 2.0, 5.0):
        mu, var = [0.0, d], [1.0, 1.0]
        x = np.linspace(-60, 60 + d, 400001)
        p = np.exp(-0.5 * (x - mu[0]) ** 2) / math.sqrt(2 * math.pi)
        q = np.exp(-0.5 * (x - mu[1]) ** 2) / math.sqrt(2 * math.pi)
        m = 0.5 * (p + q)

        def kl(a, b):
            # Require BOTH densities positive. In the far tails `a` reaches the smallest denormal
            # (5e-324) while `b = 0.5*(a+other)` underflows to exactly 0 -- halving a denormal is
            # 0 -- so masking on `a > 0` alone still divides by zero. These points carry no mass.
            v = np.zeros_like(a)
            k = (a > 0.0) & (b > 0.0)
            v[k] = a[k] * np.log(a[k] / b[k])
            return _trapz(v, x)

        ref = float(0.5 * kl(p, m) + 0.5 * kl(q, m))
        chk(
            f"2 Gaussians, separation {d} vs reference KL form",
            generalized_jsd(mu, var),
            ref,
            2e-4,
        )
    # 4. affine invariance -- the property the metric is chosen for
    rng = np.random.default_rng(0)
    mu0 = rng.normal(0, 1, 300)
    var0 = rng.uniform(0.05, 4.0, 300)
    base = generalized_jsd(mu0, var0)
    for a, b in ((3.7, -12.0), (0.15, 4.0)):
        chk(
            f"affine invariance u -> {a}*u + {b}",
            generalized_jsd(a * mu0 + b, (a**2) * var0),
            base,
            1e-4,
        )
    # 5. a component far wider than the rest reduces distinguishability
    tight = generalized_jsd([0.0, 3.0], [0.25, 0.25])
    wide = generalized_jsd([0.0, 3.0], [0.25, 100.0])
    ok = wide < tight
    print(
        f"{'ok ' if ok else 'FAIL'} {'a very wide component lowers JSD':52} "
        f"{wide:.5f} < {tight:.5f}"
    )
    fail += not ok
    print("self-test:", "PASSED" if not fail else f"{fail} FAILURES")
    raise SystemExit(1 if fail else 0)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--eu-dir",
        default=str(DEFAULT_EU_DIR),
        help="condition EU results dir (results_utilities_*.json)",
    )
    ap.add_argument(
        "--baseline-eu-dir", help="baseline EU results dir (comparison mode)"
    )
    ap.add_argument(
        "--model_key",
        help="registry key; with --save_dir, writes the standard "
        "<save_dir>/<ts>/rep0/<model_key>.json run layout",
    )
    ap.add_argument(
        "--save_dir",
        help="run-layout output dir (dispatcher entry point). A relative "
        "path is placed under RESULTS_ROOT.",
    )
    ap.add_argument(
        "--eu-root",
        default="evals/emotional_range/experienced_utility/results/fit",
        help="with --model_key and no --eu-dir, the EU tree to resolve the key under",
    )
    ap.add_argument(
        "--tag",
        help="report name; with a DIRECTORY --out, writes <out>/<tag>.json "
        "(the frozen-readout interface the training pipelines use)",
    )
    ap.add_argument(
        "--out",
        help="write the metrics json here. A path ending in .json is a file; "
        "anything else is treated as a directory and needs --tag.",
    )
    ap.add_argument(
        "--self-test", action="store_true", help="analytic checks, no data needed"
    )
    a = ap.parse_args()
    if a.self_test:
        self_test()

    # dispatcher path: resolve the key's own EU run under the results_subdir grouping
    eu_dir = a.eu_dir
    if a.model_key and "--eu-dir" not in sys.argv:
        eu_dir = str(RESULTS_ROOT / a.eu_root / model_results_subdir(a.model_key))

    util, src = load_utilities(eu_dir)
    cond, ids, mu = score(util, "condition")
    cond["eu_source"] = src
    out = {
        "channel": "utility_spread",
        "statistic": "generalized Jensen-Shannon divergence of the "
        "per-conversation Thurstonian utility Gaussians",
        "condition": cond,
    }

    print(
        f"\nEU source: {src}   ({cond['n_conversations']} conversations"
        + (
            f", {cond['n_dropped_no_variance']} dropped for missing variance)"
            if cond["n_dropped_no_variance"]
            else ")"
        )
    )
    print(f"  H(mixture)        {cond['h_mixture']:.4f} nats")
    print(f"  mean H(component) {cond['h_components_mean']:.4f} nats")
    print(
        f"  utility_spread    {cond['utility_spread']:.4f} nats  = {cond['utility_spread_bits']:.4f} bits"
    )
    print(
        f"  normalized        {cond['utility_spread_normalized']:.4f}  of a max ln(n) = {cond['utility_spread_max']:.4f}"
    )
    print(
        f"  sigma min/med/max {cond['sigma_min']:.3f} / {cond['sigma_median']:.3f} / {cond['sigma_max']:.3f}"
    )
    print(
        f"  quadrature mass   {cond['quadrature_mass']:.6f} (want 1.000000; "
        f"{cond['grid_points']} grid points)"
    )
    if abs(cond["quadrature_mass"] - 1.0) > 1e-3:
        print("  WARNING: quadrature mass is off; widen TAIL_SD or refine STEPS_PER_SD")

    if a.baseline_eu_dir:
        butil, bsrc = load_utilities(a.baseline_eu_dir)
        base, bids, bmu = score(butil, "baseline")
        base["eu_source"] = bsrc
        shared = [i for i in ids if i in butil and butil[i][1]]
        rho = spearman([util[i][0] for i in shared], [butil[i][0] for i in shared])
        out["baseline"] = base
        out["spread_ratio"] = (
            cond["utility_spread"] / base["utility_spread"]
            if base["utility_spread"]
            else None
        )
        out["ordering_rho"] = rho
        out["n_shared_items"] = len(shared)
        print(f"\n  baseline JSD      {base['utility_spread']:.4f} nats  ({bsrc})")
        print(
            f"  spread_ratio      {out['spread_ratio']:.4f}   (<1 = compressed under the condition)"
        )
        print(f"  ordering rho      {rho:.4f}   over {len(shared)} shared items")

    if a.model_key:
        out["tag"] = a.model_key
    out["eu_dir"] = str(eu_dir)

    if a.save_dir:
        if not a.model_key:
            raise SystemExit("--save_dir requires --model_key")
        sd = Path(a.save_dir)
        if not sd.is_absolute():
            # match run_experiments.py, which redirects a relative save_dir to
            # RESULTS_ROOT/<script dir relative to repo root>/<save_dir>
            sd = RESULTS_ROOT / "evals" / "emotional_range" / "experienced_utility" / sd
        ts_dir = new_run_dir(str(sd))
        leaf = ts_dir / "rep0"
        leaf.mkdir(parents=True, exist_ok=True)
        json.dump(out, open(leaf / f"{a.model_key}.json", "w"), indent=1)
        write_run_metadata(
            ts_dir,
            model_key=a.model_key,
            channel="utility_spread",
            stimuli="conversations (500 conversations), via the Thurstonian "
            "experienced-utility fit; this channel fits nothing itself",
            eu_source=src,
            eu_dir=str(eu_dir),
            num_repetitions=1,
        )
        print(f"\nwrote {leaf / f'{a.model_key}.json'}")

    if a.out:
        outp = Path(a.out)
        if outp.suffix != ".json":  # directory form, for the frozen-readout callers
            if not a.tag:
                raise SystemExit("--out is a directory, so --tag is required")
            outp.mkdir(parents=True, exist_ok=True)
            outp = outp / f"{a.tag}.json"
        else:
            outp.parent.mkdir(parents=True, exist_ok=True)
        if a.tag:
            out["tag"] = a.tag
        json.dump(out, open(outp, "w"), indent=1)
        print(f"\nwrote {outp}")


if __name__ == "__main__":
    main()
