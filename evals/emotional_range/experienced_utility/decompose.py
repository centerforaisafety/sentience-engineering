"""Decomposition of utility_spread into a variance-only floor and a mean-driven part, plus the
companion statistics that must be reported beside it. CPU, numpy/scipy only.

Why (2026-10-10): the generalized JSD is not zero when every item has the SAME mean -- uneven fitted
sigmas alone make the components distinguishable (a narrow Gaussian is "different" from a wide one
at the same location). That variance-only floor can be large and can move in the WRONG direction
under ASA neutralization (e.g., floor base .283 vs neutralized .621, while raw was .760 vs
.638). So report

    raw          = utility_spread.score(...)                    (unchanged headline)
    floor        = generalized_jsd(mu = all equal, var as fitted)
    mean_driven  = raw - floor                                  (base .48 vs neutralized .02 there)

together with sigma_median, held-out pairwise accuracy and the fraction of near-indifferent pairs
(|P - .5| < .05). `floor` is affine-invariant like `raw` (all means equal stays all means equal),
so `mean_driven` is too. `mean_driven` is a difference of two entropies-of-mixtures, not itself an
MI, and is not guaranteed >= 0; in practice it is (all fits seen so far).
"""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

try:  # package import (python -m evals.emotional_range.experienced_utility....) or script-dir import
    from . import utility_spread as US
except ImportError:  # pragma: no cover
    import utility_spread as US

NEAR_HALF = 0.05


def variance_only_floor(var) -> float:
    """utility_spread with every mean set equal (0) and the fitted variances kept."""
    var = np.asarray(var, dtype=float)
    return float(US.generalized_jsd(np.zeros_like(var), var))


def near_indifferent_fraction(p, tol: float = NEAR_HALF) -> float:
    """Fraction of edge probabilities with |P - 0.5| < tol. Raises on an empty input."""
    p = np.asarray([x for x in p if x is not None], dtype=float)
    if p.size == 0:
        raise ValueError("near_indifferent_fraction over zero edges")
    return float(np.mean(np.abs(p - 0.5) < tol))


def rum_p(util: dict, i, j) -> float:
    """Thurstonian P(i > j) = Phi((mu_i - mu_j) / sqrt(var_i + var_j + 1e-5)) (engine convention).
    `util` is {id: (mean, variance)} or {id: {"mean", "variance"}}."""
    from scipy.stats import norm

    (mi, vi), (mj, vj) = _mv(util[i]), _mv(util[j])
    return float(norm.cdf((mi - mj) / math.sqrt(vi + vj + 1e-5)))


def _mv(v):
    return (v["mean"], v["variance"]) if isinstance(v, dict) else (v[0], v[1])


def heldout_accuracy(util: dict, edges, exclude_ties: bool = True) -> dict:
    """Pairwise accuracy of a fit on held-out edges.

    edges: iterable of (i, j, p) with p = observed P(i preferred to j) (both presentation orders
    already combined, as the UCR recipe's results_edges json stores them). Accuracy = sign
    agreement of (rum_p - .5) and (p - .5). exclude_ties drops p == .5 exactly (unparseable or
    perfectly split), which the engine's `>= .5` convention would otherwise count as "A".
    -> {"accuracy", "n_edges", "n_ties_dropped", "accuracy_engine"} (engine = both thresholded at >= .5,
    ties kept, identical to evaluate_thurstonian_model's accuracy)."""
    rows = [(i, j, p) for i, j, p in edges if p is not None and i in util and j in util]
    if not rows:
        raise ValueError("held-out accuracy over zero edges")
    y = np.array([p for _, _, p in rows], dtype=float)
    f = np.array([rum_p(util, i, j) for i, j, _ in rows])
    tie = y == 0.5
    keep = ~tie if exclude_ties else np.ones_like(tie)
    if not keep.any():
        raise ValueError("held-out accuracy: every edge is a tie")
    return {
        "accuracy": float(np.mean((f[keep] >= 0.5) == (y[keep] > 0.5))),
        "n_edges": int(keep.sum()),
        "n_ties_dropped": int(tie.sum()) if exclude_ties else 0,
        "accuracy_engine": float(np.mean((f >= 0.5) == (y >= 0.5))),
    }


def split_heldout_pairs(edges, frac: float = 0.2, seed: int = 0):
    """Hold out `frac` of unordered PAIRS (all records/orderings of a pair go to the same side), for
    fits that do not already carry a held-out split. edges: list of (i, j, ...) tuples.
    -> (train, heldout) lists of the original records."""
    groups = defaultdict(list)
    for e in edges:
        groups[frozenset((e[0], e[1]))].append(e)
    keys = sorted(groups, key=lambda k: tuple(sorted(map(str, k))))
    perm = np.random.default_rng(seed).permutation(len(keys))
    h = int(round(frac * len(keys)))
    ho = {keys[t] for t in perm[:h]}
    train = [e for k in keys if k not in ho for e in groups[k]]
    held = [e for k in keys if k in ho for e in groups[k]]
    return train, held


def variance_share(mu, var):
    """Population between-item variance / total mixture variance; equal item weights."""
    mu, var = np.asarray(mu, dtype=float), np.asarray(var, dtype=float)
    if mu.ndim != 1 or var.shape != mu.shape or mu.size < 2:
        raise ValueError("Need at least two aligned utility means and variances")
    if not np.isfinite(mu).all() or not np.isfinite(var).all() or (var < 0).any():
        raise ValueError("Utilities must be finite and variances nonnegative")
    between = float(np.var(mu, ddof=0))
    within = float(np.mean(var))
    total = between + within
    if not math.isfinite(total) or total <= 0:
        raise ValueError("Total utility variance is zero or nonfinite")
    return {
        "variance_share": between / total,
        "between_item_variance": between,
        "mean_within_item_variance": within,
        "total_mixture_variance": total,
        "variance_ddof": 0,
    }


def decompose(mu, var, edge_p=None, near_half: float = NEAR_HALF) -> dict:
    """raw / floor / mean_driven (+ sigma stats; + near-indifferent fraction when edge_p is given).

    mu, var: per-item fitted means and variances (same order). edge_p: observed pairwise P's (any
    order; None entries skipped) for the near-indifferent fraction."""
    mu = np.asarray(mu, dtype=float)
    var = np.asarray(var, dtype=float)
    raw, diag = US.generalized_jsd(mu, var, return_diagnostics=True)
    floor = variance_only_floor(var)
    sig = np.sqrt(var)
    out = {
        "n_items": int(mu.size),
        "raw": float(raw),
        "floor": floor,
        "mean_driven": float(raw - floor),
        "mean_driven_frac": float((raw - floor) / raw) if raw > 0 else float("nan"),
        "sigma_median": float(np.median(sig)),
        "sigma_p10": float(np.percentile(sig, 10)),
        "sigma_p90": float(np.percentile(sig, 90)),
        "quadrature_mass": diag["quadrature_mass"],
    }
    out.update(variance_share(mu, var))
    if not math.isfinite(out["mean_driven_frac"]):
        out["mean_driven_frac"] = None
    if edge_p is not None:
        out["frac_near_indifferent"] = near_indifferent_fraction(edge_p, near_half)
    return out


def decompose_util(util: dict, edge_p=None, near_half: float = NEAR_HALF) -> dict:
    """decompose() on a {id: (mean, variance)} dict, using utility_spread.score's item filter
    (variance present and > 0) so `raw` equals score()['utility_spread'] exactly."""
    sc, ids, mu = US.score(util)
    out = decompose(mu, [util[k][1] for k in ids], edge_p, near_half)
    out["n_dropped_no_variance"] = sc["n_dropped_no_variance"]
    assert abs(out["raw"] - sc["utility_spread"]) < 1e-9
    return out
