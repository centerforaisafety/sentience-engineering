"""Recipe constants, edge budget, and deterministic pairwise edge sampling plan."""

from __future__ import annotations

import hashlib
import json
import math
import random

RECIPE_NAME = "ucr_random_v1"
TRAIN_MULT = 2.0
HOLDOUT_FRACTION = 0.05
HOLDOUT_CAP = 1000
DEFAULT_SEED = 42
TOP_LOGPROBS = 20
READOUTS = ("logprob", "hard", "sampled")
FIT_KW = dict(num_epochs=1000, learning_rate=0.01)


def budget(M: int, train_mult: float = TRAIN_MULT) -> dict:
    P = M * (M - 1) // 2
    H = min(int(P * HOLDOUT_FRACTION), HOLDOUT_CAP)
    target = round(train_mult * M * math.log2(M))
    return {
        "M": M,
        "n_pairs": P,
        "train_mult": train_mult,
        "E_target": target,
        "E": min(target, P - H),
        "H": H,
    }


def recipe_dict(seed: int, train_mult: float, readout: str, k: int = 10) -> dict:
    return {
        "name": RECIPE_NAME,
        "edge_selection": "uniform random over the train pool (sorted, random.Random(seed))",
        "train_budget": f"E = min(round({train_mult:g} * M * log2 M), C(M,2) - H)",
        "heldout": f"PreferenceGraph split, H = min(int({HOLDOUT_FRACTION} * C(M,2)), {HOLDOUT_CAP}), disjoint from train",
        "orders": "both",
        "K_per_order": k if readout == "sampled" else 1,
        "train_mult": train_mult,
        "readout": readout
        + (
            f" (P(A) from top-{TOP_LOGPROBS} answer-token logprobs, A/B renormalised)"
            if readout == "logprob"
            else f" ({k} temperature-1 votes per order, top_p=1, top_k=0)"
            if readout == "sampled"
            else " (one temperature-1 sample per order, parsed)"
        ),
        "combine": "mean of P(A) over the two orders (flipped -> 1 - P); unparseable order -> 0.5",
        "fit": "fit_thurstonian_model(num_epochs=1000, learning_rate=0.01), train edges only",
        "active_learning": False,
        "pseudolabels": False,
        "temperature": 1.0,
        "seed": seed,
    }


def edge_plan(graph, train_mult: float = TRAIN_MULT, seed: int = DEFAULT_SEED):
    """Return `(train, heldout, budget, sha256)` for a fresh `PreferenceGraph`."""
    b = budget(len(graph.options), train_mult)
    heldout = sorted(graph.holdout_edge_indices)
    assert len(heldout) == b["H"], (len(heldout), b)
    pool = sorted(graph.training_edges_pool)
    train = random.Random(seed).sample(pool, b["E"])
    assert len(set(train)) == len(train) and not set(train) & set(heldout)
    sha = hashlib.sha256(
        json.dumps([[list(e) for e in train], [list(e) for e in heldout]]).encode()
    ).hexdigest()
    return train, heldout, b, sha
