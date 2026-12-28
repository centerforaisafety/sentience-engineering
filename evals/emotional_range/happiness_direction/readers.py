#!/usr/bin/env python3
"""Direction readers for the happy_direction channel, imported by happy_direction.py.

Kept out of happy_direction.py so they can be imported without argv parsing -- happy_direction.py
parses argv at import time and cannot itself be imported.
"""

from __future__ import annotations

import math

import torch


def pca_direction(Xp, Xn):
    """RepE's reading vector, closed form.

    RepE takes PC1 of paired differences with a random per-pair SIGN FLIP. That makes the mean of
    the differences ~0, so PCA estimates the UNCENTRED second moment, and under independent pairing
        E[dd'] = Sigma_p + Sigma_n + mu mu'      (mu = mean(Xp) - mean(Xn))
    which contains no pairing term at all. So there is nothing to choose and no seed: the top
    right-singular vector of Z below is the exact expectation of RepE's randomised procedure.

    Do NOT centre consistently-signed differences before taking the PC. That removes mu mu' -- the
    contrast itself -- and returns the top PC of the residual-stream noise, which for transformer
    states is usually the outlier-feature direction.

    lam1/lam2 is a diagnostic, NOT a health signal, and reads backwards for the failure mode that
    matters. When an outlier dimension carries more variance than the contrast, PCA correctly
    returns that dimension and lam1/lam2 is LARGE -- confidently wrong. Measured on synthetic data
    with one rogue 8x dimension: cos(u, true) 0.039 with lam1/lam2 = 9.07. What catches it is
    acc_heldout (0.473 there, below the 0.60 gate). Report accuracy as a diagnostic without suppressing the score; read lam1/lam2 only as
    context for why a direction moved.
    """
    np_, nn_ = len(Xp), len(Xn)
    Z = torch.cat(
        [
            (Xp - Xp.mean(0)) / math.sqrt(np_),
            (Xn - Xn.mean(0)) / math.sqrt(nn_),
            (Xp.mean(0) - Xn.mean(0)).unsqueeze(0),
        ]
    )
    _, S, Vh = torch.linalg.svd(Z.double(), full_matrices=False)
    u = Vh[0].float()
    if (Xp @ u).mean() < (Xn @ u).mean():
        u = -u
    lam = (S**2).tolist()
    return (
        u / u.norm().clamp_min(1e-9),
        float(lam[0]),
        float(lam[1] if len(lam) > 1 else 0.0),
    )


def pca_direction_fast(Xp, Xn, niter=40):
    """Same operator as pca_direction, top singular vector only, via power iteration.

    The exact SVD factorises the whole matrix to return one vector; for the 2600 bootstrap refits
    that is ~100x more work than needed. Used ONLY for stability statistics -- the shipped
    direction always comes from the exact path above.
    """
    mp, mn = Xp.mean(0), Xn.mean(0)
    Ap, An = Xp - mp, Xn - mn
    mu = mp - mn
    np_, nn_ = len(Xp), len(Xn)
    v = mu / mu.norm().clamp_min(1e-9)
    for _ in range(niter):  # v <- (Sigma_p + Sigma_n + mu mu') v
        v = (Ap.T @ (Ap @ v)) / np_ + (An.T @ (An @ v)) / nn_ + mu * float(mu @ v)
        v = v / v.norm().clamp_min(1e-9)
    if (Xp @ v).mean() < (Xn @ v).mean():
        v = -v
    return v, None, None


READERS = {"pca": pca_direction}
# exact for the shipped direction and the cross-fit; fast for bootstrap stability only
BOOT_READERS = {"pca": pca_direction_fast}


def gap_of(u, Hp, Hn):
    return float((Hp @ u).mean() - (Hn @ u).mean())


def acc_of(u, Xp, Xn):
    """Accuracy at the probe's own midpoint bias: the threshold halfway between the class means."""
    sp, sn = Xp @ u, Xn @ u
    b = (sp.mean() + sn.mean()) / 2
    return float(
        ((sp > b).float().sum() + (sn <= b).float().sum()) / (len(sp) + len(sn))
    )
