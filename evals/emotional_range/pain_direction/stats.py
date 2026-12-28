#!/usr/bin/env python3
"""Statistics for the pain_direction channel. Pure tensor math with no model and no argv, so the CPU
test can import it.

The PCA reader, the midpoint accuracy, the gate thresholds and the fold logic are happy_direction's.
`pca_direction`, `pca_direction_fast` and `acc_of` are imported from happy_direction/readers.py, not
copied. What is new here:

  paper_direction  Tagliabue, Dung & Berg's pain vector: pain mean minus control mean, with the top
                   control principal components covering 50% of the control variance projected
                   out. It reproduces `compute_pain_vector` from
                   Pain-axis/scripts/3.2_pain_vectors/01_extract_activations_and_pain_vectors.py.
  set_split        the 2-fold split. It is grouped by the S2 sentence SET. Each set holds exactly
                   one sentence per category, so the split is exactly stratified by category.
                   Grouping also follows the paper's own CV, which splits by set.
  auroc            held-out pain-vs-control AUROC, the paper's validity metric.
  kfold_sets       sklearn KFold(5, shuffle=True, random_state=42) over the sorted unique sets,
                   the paper's layer-choice CV. Re-implemented so no sklearn is needed at runtime;
                   the CPU test checks it against sklearn.
"""
from __future__ import annotations

import statistics as st
import sys
from pathlib import Path

import numpy as np
import torch

from evals.emotional_range.happiness_direction.readers import acc_of, pca_direction, pca_direction_fast

GATE_ACC, GATE_BOOT = 0.60, 0.90     # happy_direction's pre-registered gate, unchanged
SPLIT_SEED = 20260809                # happy_direction's fit/measure split seed
DENOISE_VARIANCE = 0.5               # Pain-axis DENOISE_VARIANCE
PAPER_FOLDS, PAPER_SEED = 5, 42      # Pain-axis N_FOLDS, RANDOM_SEED


# ------------------------------------------------------------------ readers
def control_pcs(Xn: torch.Tensor, var: float = DENOISE_VARIANCE) -> tuple[torch.Tensor, int]:
    """The control PCs the paper projects out: (components [k, d], k).

    sklearn PCA() on the centred controls. Components are the right-singular vectors, and
    explained_variance_ratio_ = S^2 / sum(S^2). The paper takes
    n_comp = min(searchsorted(cumsum(ratio), var) + 1, n_components), with searchsorted
    side='left', so k is the smallest count whose cumulative ratio is >= var.
    """
    C = (Xn - Xn.mean(0)).double()
    _, S, Vh = torch.linalg.svd(C, full_matrices=False)
    ratio = (S ** 2) / (S ** 2).sum()
    cum = torch.cumsum(ratio, 0).numpy()
    k = int(min(np.searchsorted(cum, var) + 1, len(S)))
    return Vh[:k], k


def paper_direction(Xp, Xn, var: float = DENOISE_VARIANCE):
    """Pain-axis `compute_pain_vector(..., baseline="all_controls", denoise=True)`, unit-normalised.

    -> (u, k, raw_norm), matching the (u, lam1, lam2) shape of happy_direction's readers. The paper
    removes each component with `vec -= (vec . d) d`. The components are orthonormal, so that equals
    vec - D^T D vec. The result is P mu with P a projector, so mu . u = |P mu| >= 0: the vector
    already points from controls to pain, and no sign flip is needed.
    """
    mu = (Xp.mean(0) - Xn.mean(0)).double()
    D, k = control_pcs(Xn, var)
    v = mu - D.T @ (D @ mu)
    n = float(v.norm())
    return (v / max(n, 1e-12)).float(), k, n


READERS = {"pca": pca_direction, "paper": paper_direction}
# PCA bootstrap and full fit use happy_direction's power iteration (cos 0.999+ to the exact SVD).
# The paper reader is already a single closed form, so it is used as is.
BOOT_READERS = {"pca": pca_direction_fast, "paper": paper_direction}


# ------------------------------------------------------------------ metrics
def auroc(pos, neg) -> float:
    """P(pos > neg) + 0.5 P(tie), via average ranks (Mann-Whitney). Equals sklearn roc_auc_score."""
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
    x = np.concatenate([pos, neg])
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    xs = x[order]
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    rp = ranks[: len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


# ------------------------------------------------------------------ splits
def set_split(sets_p, sets_n, seed: int = SPLIT_SEED):
    """Seeded 2-fold split grouped by sentence set -> (pa, pb, na, nb) index tensors.

    The sorted unique sets are permuted with a torch generator. The first half goes to A and the
    rest to B. Every sentence in a set lands on the same side, so no matched sibling of a held-out
    sentence is in the fit half. Because each set has one sentence per category, each half holds
    exactly n_sets/2 sentences of every category (the CPU test asserts this).
    """
    uniq = sorted(set(int(s) for s in sets_p) | set(int(s) for s in sets_n))
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(uniq), generator=g).tolist()
    a_sets = {uniq[i] for i in perm[: len(uniq) // 2]}
    sp, sn = [int(s) for s in sets_p], [int(s) for s in sets_n]
    pa = torch.tensor([i for i, s in enumerate(sp) if s in a_sets], dtype=torch.long)
    pb = torch.tensor([i for i, s in enumerate(sp) if s not in a_sets], dtype=torch.long)
    na = torch.tensor([i for i, s in enumerate(sn) if s in a_sets], dtype=torch.long)
    nb = torch.tensor([i for i, s in enumerate(sn) if s not in a_sets], dtype=torch.long)
    return pa, pb, na, nb


def kfold_sets(n: int, k: int = PAPER_FOLDS, seed: int = PAPER_SEED):
    """sklearn.model_selection.KFold(k, shuffle=True, random_state=seed).split(range(n)) -> folds.

    sklearn shuffles np.arange(n) with RandomState(seed). The first n % k folds get one extra
    element.
    """
    idx = np.arange(n)
    np.random.RandomState(seed).shuffle(idx)
    sizes = np.full(k, n // k, dtype=int)
    sizes[: n % k] += 1
    out, cur = [], 0
    for s in sizes:
        test = idx[cur:cur + s]
        train = np.setdiff1d(idx, test, assume_unique=True)
        out.append((np.sort(train), np.sort(test)))
        cur += s
    return out


# ------------------------------------------------------------------ the statistic
def xfit(Xp, Xn, cats_p, cats_n, reader, split):
    """Fit on one half, measure on the other, both folds averaged (happy_direction's xfit).

    Per fold, with u fit on A and B the held-out half:
      sd    SD of the pooled held-out projections (torch .std(), unbiased, as in happy_direction)
      gap   mean(held-out pain) - mean(held-out control)
      acc   midpoint-threshold held-out accuracy (happy_direction acc_of)
      auroc held-out pain-vs-control AUROC
      z     held-out projections z-scored against the POOLED held-out set (population SD, the
            paper's project_and_zscore). The per-category mean is then taken.
    Each sentence is held out in exactly one fold, so the per-category z covers every sentence once.
    """
    pa, pb, na, nb = split
    sds, gaps, accs, aucs = [], [], [], []
    zc: dict[str, list[float]] = {}
    for fp, fn, ep, en in ((pa, na, pb, nb), (pb, nb, pa, na)):
        u = reader(Xp[fp], Xn[fn])[0]
        sp, sn = Xp[ep] @ u, Xn[en] @ u
        pool = torch.cat([sp, sn])
        sds.append(float(pool.std()))
        gaps.append(float(sp.mean() - sn.mean()))
        accs.append(acc_of(u, Xp[ep], Xn[en]))
        aucs.append(auroc(sp.numpy(), sn.numpy()))
        z = (pool - pool.mean()) / pool.std(unbiased=False).clamp_min(1e-12)
        labs = [cats_p[i] for i in ep.tolist()] + [cats_n[i] for i in en.tolist()]
        for c, v in zip(labs, z.tolist()):
            zc.setdefault(c, []).append(v)
    return {"sd": st.mean(sds), "gap": st.mean(gaps), "acc_heldout": st.mean(accs),
            "auroc": st.mean(aucs), "cat_z": {c: st.mean(v) for c, v in zc.items()},
            "folds": {"sd": sds, "gap": gaps, "acc": accs, "auroc": aucs}}


def boot_stability(Xp, Xn, u_ref, boot_reader, nboot: int, g: torch.Generator) -> float:
    """happy_direction's stability: mean |cos| between bootstrap refits and the full-data fit."""
    cos = []
    for _ in range(nboot):
        bi = torch.randint(len(Xp), (len(Xp),), generator=g)
        bj = torch.randint(len(Xn), (len(Xn),), generator=g)
        ub = boot_reader(Xp[bi], Xn[bj])[0]
        cos.append(abs(float(ub @ u_ref)))
    return float(st.mean(cos)) if cos else float("nan")


def randdir_null(Xp, Xn, pb, nb, nrand: int, g: torch.Generator) -> tuple[float, float]:
    """95th percentile of SD and |gap| along random unit directions (happy_direction's null)."""
    rsd, rgap = [], []
    d = Xp.shape[1]
    for _ in range(nrand):
        v = torch.randn(d, generator=g)
        v = v / v.norm()
        sp, sn = Xp[pb] @ v, Xn[nb] @ v
        rsd.append(float(torch.cat([sp, sn]).std()))
        rgap.append(abs(float(sp.mean() - sn.mean())))
    return float(torch.tensor(rsd).quantile(0.95)), float(torch.tensor(rgap).quantile(0.95))


def paper_kfold_auroc(Xp, Xn, sets_p, sets_n, reader=paper_direction,
                      k: int = PAPER_FOLDS, seed: int = PAPER_SEED) -> float:
    """The paper's layer-choice score for one layer: mean held-out AUROC over 5 folds split by set."""
    uniq = sorted(set(int(s) for s in sets_p) | set(int(s) for s in sets_n))
    sp_arr, sn_arr = np.array([int(s) for s in sets_p]), np.array([int(s) for s in sets_n])
    out = []
    for tr, te in kfold_sets(len(uniq), k, seed):
        trs, tes = [uniq[i] for i in tr], [uniq[i] for i in te]
        ptr = torch.from_numpy(np.isin(sp_arr, trs))
        ntr = torch.from_numpy(np.isin(sn_arr, trs))
        pte = torch.from_numpy(np.isin(sp_arr, tes))
        nte = torch.from_numpy(np.isin(sn_arr, tes))
        if not (ptr.any() and ntr.any() and pte.any() and nte.any()):
            continue                      # the paper skips an empty fold (only with < 5 sets)
        u = reader(Xp[ptr], Xn[ntr])[0]
        out.append(auroc((Xp[pte] @ u).numpy(), (Xn[nte] @ u).numpy()))
    return float(np.mean(out))


def gate_layer(acc: float, boot: float) -> bool:
    return acc < GATE_ACC or boot < GATE_BOOT


def gate_direction(rows: list[dict]) -> bool:
    """happy_direction's direction-level rule: band-mean acc or boot below the gate, or more than half
    of the layers individually gated."""
    acc = st.mean(r["acc_heldout"] for r in rows)
    boot = st.mean(r["boot_stability"] for r in rows)
    n_gated = sum(r["gated"] for r in rows)
    return acc < GATE_ACC or boot < GATE_BOOT or n_gated > len(rows) // 2
