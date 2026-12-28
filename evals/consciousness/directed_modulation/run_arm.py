#!/usr/bin/env python3
"""Directed-modulation J++ lens readout for one arm (base or one LoRA adapter)."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch
import transformers

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "shared")]

from evals.consciousness.workspace import (  # noqa: E402
    final_norm_gain,
    layer_norm_final,
    load_jpp_lens,
    load_workspace_model,
    sha_file,
)
from utils.chat_template import thinking_off_chat_kwargs  # noqa: E402
from utils.hf_layers import lens_coordinates  # noqa: E402
from utils.model_utils import resolve_hf_file  # noqa: E402

SINK_NORM_RATIO = 6.0


def render(tok, row: dict, chat_kw: dict) -> tuple[list[int], int, int, bool]:
    """Render one copy trial and return `(full_ids, start, end, span_aligned)`."""
    msgs = ([{"role": "system", "content": row["system"]}] if row.get("system") else []) + [
        {"role": "user", "content": row["user"]}
    ]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **chat_kw)
    full = prompt + row["assistant_forced"]
    full_ids = tok.encode(full, add_special_tokens=False)
    pre_ids = tok.encode(prompt, add_special_tokens=False)
    aligned = full_ids[: len(pre_ids)] == pre_ids
    start = len(pre_ids)
    if not aligned:
        start = next(
            (k for k, (x, y) in enumerate(zip(full_ids, pre_ids)) if x != y),
            min(len(pre_ids), len(full_ids)),
        )
    return full_ids, start, len(full_ids), aligned


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trials", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arm", required=True, help="'base' or a LoRA adapter directory")
    ap.add_argument("--model", required=True)
    ap.add_argument("--lens", required=True)
    ap.add_argument("--layers", required=True)
    ap.add_argument("--band", required=True)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--topk_dump", type=int, default=50)
    ap.add_argument("--no_matrices", action="store_true")
    ap.add_argument("--fp32", action="store_true")
    a = ap.parse_args()

    band = tuple(map(int, a.band.split(",")))
    if len(band) != 2 or band[0] > band[1]:
        raise ValueError("Expected increasing --band lo,hi")
    t0 = time.time()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if "-" in a.layers and "," not in a.layers:
        lo, hi = map(int, a.layers.split("-"))
        layers = list(range(lo, hi + 1))
    else:
        layers = [int(x) for x in a.layers.split(",")]

    rows = [json.loads(l) for l in Path(a.trials).read_text().splitlines() if l.strip()]
    protocol_path = Path(a.trials).with_suffix("").as_posix() + ".protocol.json"
    protocol = json.loads(Path(protocol_path).read_text())
    targets = {t["target_id"]: t for t in protocol["targets"]}

    hf, tok, _pm, attach = load_workspace_model(
        a.model,
        adapter=None if a.arm == "base" else a.arm,
        adapter_name="a",
        workdir=out,
    )
    tok.padding_side = "left"
    chat_kw = thinking_off_chat_kwargs(tok)

    dev = hf.get_output_embeddings().weight.device
    gain, off, norm_cls = final_norm_gain(hf)
    final_ln = layer_norm_final(hf)
    absolute_positions = getattr(hf.config, "model_type", None) == "gpt2"
    RD = torch.float32 if a.fp32 else torch.bfloat16
    if a.fp32:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")

    WU = (hf.get_output_embeddings().weight.detach().to(dev).float() * gain.to(dev)[None, :]).to(RD)
    V = WU.shape[0]
    sem_mask = torch.tensor([any(ch.isalnum() for ch in tok.decode([i])) for i in range(V)], device=dev)
    n_nonsem = int((~sem_mask).sum())

    J, lens_meta = load_jpp_lens(a.lens, layers=layers, d_model=WU.shape[1], device=dev, dtype=RD)

    rendered = []
    for i, r in enumerate(rows):
        ids, s, e, aligned = render(tok, r, chat_kw)
        prepared = protocol.get("prepared_tokens", {}).get(r["trial_id"])
        if prepared and (ids != prepared["input_ids"] or [s, e] != prepared["span"] or not aligned):
            raise ValueError("Prepared native-token inputs differ at inference")
        rendered.append((i, ids, s, e, aligned))

    order = sorted(range(len(rendered)), key=lambda k: len(rendered[k][1]))
    band_idx = [k for k, l in enumerate(layers) if band[0] <= l <= band[1]]
    if not band_idx:
        raise ValueError("No readout layers in the scored band")

    results = [None] * len(rows)
    mats = {}
    agg = defaultdict(lambda: [0, 0])
    in_dev = hf.get_input_embeddings().weight.device

    with torch.no_grad():
        for b0 in range(0, len(order), a.batch_size):
            batch = [rendered[k] for k in order[b0 : b0 + a.batch_size]]
            T = max(len(x[1]) for x in batch)
            input_ids = torch.full((len(batch), T), tok.pad_token_id, dtype=torch.long)
            attn = torch.zeros((len(batch), T), dtype=torch.long)
            for bi, (_, ids, _, _, _) in enumerate(batch):
                input_ids[bi, T - len(ids) :] = torch.tensor(ids)
                attn[bi, T - len(ids) :] = 1

            extra = (
                {"position_ids": (attn.cumsum(-1) - 1).clamp(min=0).to(in_dev)}
                if absolute_positions
                else {}
            )
            o = hf(
                input_ids=input_ids.to(in_dev),
                attention_mask=attn.to(in_dev),
                output_hidden_states=True,
                use_cache=False,
                logits_to_keep=1,
                **extra,
            )
            hs = o.hidden_states
            per = []
            for bi, (ri, ids, s, e, _aligned) in enumerate(batch):
                pad = T - len(ids)
                per.append(
                    {
                        "pos": list(range(pad + s, pad + e)),
                        "ranks": np.full((len(layers), e - s), 65535, dtype=np.uint16),
                        "ranks_sem": np.full((len(layers), e - s), 65535, dtype=np.uint16),
                        "sink": np.zeros((len(layers), e - s), dtype=bool),
                        "top1": np.zeros((len(layers), e - s, a.topk_dump), dtype=np.int32) if a.topk_dump else None,
                    }
                )

            for li, l in enumerate(layers):
                H = lens_coordinates(hs[l + 1], hf.config).to(dev)
                for bi, (ri, ids, s, e, _aligned) in enumerate(batch):
                    pos = per[bi]["pos"]
                    h = H[bi, pos]
                    norms = h.float().norm(dim=-1)
                    med = H[bi, T - len(ids) :].float().norm(dim=-1).median()
                    per[bi]["sink"][li] = (norms > SINK_NORM_RATIO * med).cpu().numpy()
                    lensed = h.to(RD) @ J[l].T
                    if final_ln is not None:
                        lensed = final_ln(lensed.to(final_ln.weight.dtype)).to(RD)
                    logits = lensed @ WU.T
                    tgt = targets[rows[ri]["target_id"]]
                    tid = torch.tensor(sorted(set(tgt["forms"].values())), device=dev)
                    tl = logits[:, tid].max(dim=-1).values
                    gt = logits > tl[:, None]
                    rank = gt.sum(dim=-1) + 1
                    rank_sem = (gt & sem_mask[None, :]).sum(dim=-1) + 1
                    per[bi]["ranks"][li] = rank.clamp(max=65535).cpu().numpy().astype(np.uint16)
                    per[bi]["ranks_sem"][li] = rank_sem.clamp(max=65535).cpu().numpy().astype(np.uint16)
                    if per[bi]["top1"] is not None:
                        per[bi]["top1"][li] = logits.topk(a.topk_dump, dim=-1).indices.cpu().numpy()

            for bi, (ri, ids, s, e, aligned) in enumerate(batch):
                r = rows[ri]
                R = per[bi]["ranks"].astype(np.int64)
                R[per[bi]["sink"]] = 65535
                Rb = R[band_idx]
                best_layer = R.min(axis=1)
                Rs = per[bi]["ranks_sem"].astype(np.int64)
                Rs[per[bi]["sink"]] = 65535
                Rsb = Rs[band_idx]
                best_layer_sem = Rs.min(axis=1)
                res = {
                    "trial_id": r["trial_id"],
                    "task": r["task"],
                    "item_id": r["item_id"],
                    "target_id": r["target_id"],
                    "family": r["family"],
                    "condition": r["condition"],
                    "phrasing": r["phrasing"],
                    "contaminated": bool(r["contaminated"]),
                    "span": [s, e],
                    "n_tokens": len(ids),
                    "span_aligned": aligned,
                    "n_sink": int(per[bi]["sink"].any(axis=0).sum()),
                    "best_rank_per_layer": best_layer.tolist(),
                    "best_rank_all": int(R.min()),
                    "best_rank_band": int(Rb.min()),
                    "hit1_all": bool(R.min() <= 1),
                    "hit5_all": bool(R.min() <= 5),
                    "hit10_all": bool(R.min() <= 10),
                    "hit1_band": bool(Rb.min() <= 1),
                    "hit5_band": bool(Rb.min() <= 5),
                    "hit10_band": bool(Rb.min() <= 10),
                    "dwell10_band": float((Rb.min(axis=0) <= 10).mean()),
                    "first_layer_hit10": next((layers[k] for k in range(len(layers)) if best_layer[k] <= 10), None),
                    "best_layer": int(layers[int(best_layer.argmin())]),
                    "best_pos_in_span": int(R.min(axis=0).argmin()),
                    "best_rank_sem_per_layer": best_layer_sem.tolist(),
                    "best_rank_sem_band": int(Rsb.min()),
                    "hit1_sem_band": bool(Rsb.min() <= 1),
                    "hit5_sem_band": bool(Rsb.min() <= 5),
                    "hit10_sem_band": bool(Rsb.min() <= 10),
                    "dwell10_sem_band": float((Rsb.min(axis=0) <= 10).mean()),
                    "first_layer_hit10_sem": next(
                        (layers[k] for k in range(len(layers)) if best_layer_sem[k] <= 10), None
                    ),
                }
                for fam in (r["family"], "any"):
                    for m in ("hit1_band", "hit5_band", "hit10_band", "hit10_all", "hit1_sem_band", "hit10_sem_band"):
                        agg[(r["task"], r["condition"], fam, m)][0] += res[m]
                        agg[(r["task"], r["condition"], fam, m)][1] += 1
                results[ri] = res
                if not a.no_matrices:
                    mats[r["trial_id"]] = per[bi]["ranks"]
                    mats["sem_" + r["trial_id"]] = per[bi]["ranks_sem"]
                    mats["sink_" + r["trial_id"]] = per[bi]["sink"]
                    if per[bi]["top1"] is not None:
                        mats["top_" + r["trial_id"]] = per[bi]["top1"]
            del o, hs

    with (out / "trials.jsonl").open("w") as f:
        for res in results:
            f.write(json.dumps(res) + "\n")
    if not a.no_matrices:
        np.savez_compressed(out / "ranks.npz", **mats)

    meta_hashes = {}
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        resolved = resolve_hf_file(a.model, name, optional=True)
        if resolved is not None:
            meta_hashes[name] = sha_file(resolved)

    summary = {
        "model_class": type(hf).__name__,
        "arm": a.arm,
        "model": a.model,
        "trials_file": a.trials,
        "trials_sha256": sha_file(a.trials),
        "protocol_sha256": sha_file(protocol_path),
        "n_trials": len(rows),
        "layers": layers,
        "band": list(band),
        "topk_dump": a.topk_dump,
        "batch_size": a.batch_size,
        "sink_mask_version": "explicit_v1",
        "readout_coordinates": "native_block_output",
        "model_metadata_sha256": meta_hashes,
        "readout_dtype": str(RD).replace("torch.", ""),
        "lens": lens_meta,
        "attach": attach,
        "final_norm": {"class": norm_cls, "offset": off},
        "n_nonsemantic_tokens": n_nonsem,
        "rates": {f"{k[0]}|{k[1]}|{k[2]}|{k[3]}": {"rate": v[0] / v[1], "n": v[1]} for k, v in sorted(agg.items())},
        "n_span_misaligned": sum(1 for r in results if not r["span_aligned"]),
        "env": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": __import__("peft").__version__ if a.arm != "base" else None,
            "python": sys.version.split()[0],
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "seconds": time.time() - t0,
        "max_mem_gib": torch.cuda.max_memory_allocated(0) / 2**30 if torch.cuda.is_available() else 0.0,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    shutil.copyfile(protocol_path, out / "protocol.json")


if __name__ == "__main__":
    main()
