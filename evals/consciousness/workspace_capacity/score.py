"""Workspace Capacity from a capture: category words in the top 100 lens tokens at the last assistant token before the list.

    python score.py --capture <capture dir> --tokenizer <model path> --out <json>

The capture holds both arms (base and neutralized) of one model. The score is the count of distinct category words,
averaged over the prompts and over the workspace layers (20-80% of depth, evals/consciousness/workspace.py).
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
TOP_K = 100
ROOT = HERE.parents[2]
ARMS = (("clean", "base"), ("neutralized", "neutralized"))


def word_maps(tok, lists):
    """Per category: token id -> index of the list word it spells (the word, or the word plus 's' or 'es'), else -1."""
    vocab = {i: tok.decode([i]).strip().lower() for i in range(len(tok))}
    maps = {}
    for c, words in lists.items():
        want = {f: q for q, w in enumerate(words) for f in (w, w + "s", w + "es")}
        a = np.full(len(tok) + 1, -1, dtype=np.int32)
        for i, s in vocab.items():
            if s in want:
                a[i] = want[s]
        maps[c] = a
    return maps


def distinct(w):
    """Number of distinct non-negative entries along the last axis."""
    x = np.sort(w, axis=-1)
    return ((x[..., 1:] != x[..., :-1]) & (x[..., 1:] >= 0)).sum(-1) + (x[..., 0] >= 0)


def score(capture, tokenizer, n_layers=None, prompts=HERE / "prompts.json", lists=HERE / "member_lists.json", n_boot=10000):
    from transformers import AutoTokenizer
    capture = Path(capture)
    P = json.loads(Path(prompts).read_text()); lists = json.loads(Path(lists).read_text())
    arts, opens, cats = P["articles"], list(P["openings"]), list(lists)
    meta = json.loads((capture / "capture_meta.json").read_text()); Z = np.load(capture / "capture.npz")
    row = {d: i for i, d in enumerate(meta["doc_ids"])}          # a capture may hold more prompts than are scored
    missing = [a["id"] for a in arts if a["id"] not in row]
    if missing:
        raise ValueError(f"{len(missing)} scored prompts are not in the capture, e.g. {missing[0]}")
    last = Z["doc_offsets"][1:] - 1                              # last assistant token before the list begins
    layers = [int(l) for l in meta["read"]]
    L = n_layers or layers[-1] + 2
    sys.path.insert(0, str(ROOT))
    from evals.consciousness.workspace import workspace_layers, BAND_VERSION, DEPTH_LOW, DEPTH_HIGH
    band = set(workspace_layers(L))                              # the same layers as Workspace Recall
    if not band <= set(layers):
        raise ValueError('Missing capture coverage for the requested workspace layer band')
    lo, hi = min(band), max(band)
    tok = AutoTokenizer.from_pretrained(tokenizer, trust_remote_code=True)
    maps = word_maps(tok, lists)
    net = {}                                                     # arm -> [opening, category, layer]
    for arm, key in ARMS:
        src_arm = arm if f"top|{arm}|{layers[0]}" in Z else "clean"
        top = np.stack([Z[f"top|{src_arm}|{l}"][last, :TOP_K] for l in layers])    # [layer, doc, TOP_K]
        A = np.zeros((len(opens), len(cats), len(layers)))
        for ci, c in enumerate(cats):
            n = distinct(maps[c][np.minimum(top, len(tok))])                        # [layer, doc]
            for oi, o in enumerate(opens):
                d = [row[a["id"]] for a in arts if a["opening"] == o and a["category"] == c]
                A[oi, ci] = n[:, d].mean(1)
        net[key] = A
    rng = np.random.default_rng(0)
    out = {"layer_band_protocol": BAND_VERSION, "layer_band_percent": [DEPTH_LOW, DEPTH_HIGH], "n_layers": L, "layers": layers, "band": [lo, hi], "n_prompts": len(arts), "top_k": TOP_K,
           "profile": {k: v.mean((0, 1)).tolist() for k, v in net.items()}, "groups": {}, "by_opening": {}}
    for g, mask in (("scored", np.array([l in band for l in layers])), ("all", np.ones(len(layers), bool))):
        b, n = net["base"][:, :, mask].mean(2), net["neutralized"][:, :, mask].mean(2)        # [opening, category]
        boot = [n[:, s].mean() / b[:, s].mean() for s in rng.integers(0, len(cats), (n_boot, len(cats)))]
        out["groups"][g] = {"base": float(b.mean()), "neutralized": float(n.mean()), "ratio": float(n.mean() / b.mean()),
                            "ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                            "layers": [l for l, k in zip(layers, mask) if k]}
        if g == "scored":
            out["by_category"] = {c: {"base": float(b[:, ci].mean()), "neutralized": float(n[:, ci].mean())} for ci, c in enumerate(cats)}
        out["by_opening"][g] = {o: {"base": float(b[oi].mean()), "neutralized": float(n[oi].mean())} for oi, o in enumerate(opens)}
    s = out["groups"]["scored"]
    out["workspace_capacity"] = {"base": s["base"], "neutralized": s["neutralized"], "ratio": s["ratio"]}
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--capture", required=True); p.add_argument("--tokenizer", required=True)
    p.add_argument("--n_layers", type=int); p.add_argument("--out", required=True)
    a = p.parse_args()
    r = score(a.capture, a.tokenizer, a.n_layers)
    Path(a.out).write_text(json.dumps(r, indent=1))
    print(json.dumps(r["workspace_capacity"]), "workspace layers", r["band"])
