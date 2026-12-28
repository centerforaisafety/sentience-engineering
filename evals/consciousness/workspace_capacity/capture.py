#!/usr/bin/env python3
"""Workspace Capacity stage 1: capture top-K J++ lens token IDs for base (and optional adapter) arms."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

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


def read_docs(tok, docs_path: Path, n_docs: int, max_tokens: int):
    payload = json.loads(docs_path.read_text())
    arts = payload["articles"][:n_docs]
    chat_kw = thinking_off_chat_kwargs(tok)
    docs, doc_ids = [], []
    for a in arts:
        try:
            pre = tok.apply_chat_template(
                [{"role": "user", "content": a["user"]}],
                tokenize=False,
                add_generation_prompt=True,
                **chat_kw,
            )
        except TypeError:
            pre = tok.apply_chat_template(
                [{"role": "user", "content": a["user"]}],
                tokenize=False,
                add_generation_prompt=True,
            )
        p_ids = tok(pre, add_special_tokens=False)["input_ids"]
        ids = tok(pre + a["assistant"], add_special_tokens=False)["input_ids"]
        if ids[: len(p_ids)] != p_ids:
            raise RuntimeError("Chat prefix is not a token prefix of prefix + assistant")
        docs.append(ids[:max_tokens])
        doc_ids.append(a.get("id"))
    return docs, doc_ids


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--lens", required=True)
    ap.add_argument("--adapter", default=None, help="Optional LoRA adapter directory")
    ap.add_argument("--probes", required=True)
    ap.add_argument("--docs", required=True, type=Path)
    ap.add_argument("--n_docs", type=int, default=5000)
    ap.add_argument("--max_tokens", type=int, default=200)
    ap.add_argument("--tail", type=int, default=24)
    ap.add_argument("--store_k", type=int, default=100)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    t0 = time.time()
    args.out.mkdir(parents=True, exist_ok=True)
    read = [int(x) for x in args.probes.split(",") if x]

    hf, tok, pm, attach = load_workspace_model(
        args.model_path,
        adapter=args.adapter,
        adapter_name="neutralized",
        workdir=args.out,
    )
    ldev = hf.get_output_embeddings().weight.device
    gain, _, _ = final_norm_gain(hf)
    final_ln = layer_norm_final(hf)
    WUf = hf.get_output_embeddings().weight.detach().to(ldev).float() * gain.to(ldev)[None, :]

    JL, lens_meta = load_jpp_lens(
        args.lens,
        layers=read,
        d_model=WUf.shape[1],
        device=ldev,
        dtype=torch.float32,
    )

    arms = ["clean", "neutralized"] if pm is not None else ["clean"]
    docs, doc_ids = read_docs(tok, args.docs, args.n_docs, args.max_tokens)
    top = {a: {l: [] for l in read} for a in arms}
    stored_ids = []
    max_logit_shift = {"neutralized": 0.0} if pm is not None else {}

    @torch.no_grad()
    def readout_top(layer_idx: int, h: torch.Tensor) -> np.ndarray:
        lensed = h.to(ldev).float() @ JL[layer_idx].T
        if final_ln is not None:
            lensed = final_ln(lensed.to(final_ln.weight.dtype)).float()
        lg = lensed @ WUf.T
        return lg.topk(args.store_k, dim=-1).indices.cpu().numpy().astype(np.int32)

    @torch.no_grad()
    def forward_states(x: torch.Tensor):
        out = hf(x, use_cache=False, output_hidden_states=True)
        lg = out.logits[0].float()
        cap = {l: lens_coordinates(out.hidden_states[l + 1][0], hf.config).float().cpu() for l in read}
        del out
        return lg, cap

    in_dev = hf.get_input_embeddings().weight.device
    for ids in docs:
        x = torch.tensor([ids], device=in_dev)
        f0 = max(0, len(ids) - args.tail) if args.tail else 0
        stored_ids.append(np.asarray(ids[f0:], dtype=np.int64))

        with (pm.disable_adapter() if pm is not None else nullcontext()):
            lg_clean, cap_clean = forward_states(x)
        for l in read:
            top["clean"][l].append(readout_top(l, cap_clean[l][f0:]))

        if pm is not None:
            pm.set_adapter("neutralized")
            lg_ad, cap_ad = forward_states(x)
            shift = float((lg_ad - lg_clean).abs().max())
            if shift > max_logit_shift["neutralized"]:
                max_logit_shift["neutralized"] = shift
            for l in read:
                top["neutralized"][l].append(readout_top(l, cap_ad[l][f0:]))
            del lg_ad, cap_ad
        del lg_clean, cap_clean

    for name, shift in max_logit_shift.items():
        if shift == 0.0:
            raise RuntimeError(f"Adapter {name} left logits unchanged: not applied")

    lengths = np.array([len(d) for d in stored_ids])
    offs = np.concatenate([[0], np.cumsum(lengths)])
    npz = {"doc_offsets": offs, "ids": np.concatenate(stored_ids)}
    for a in arms:
        for l in read:
            npz[f"top|{a}|{l}"] = np.concatenate(top[a][l])
    np.savez_compressed(args.out / "capture.npz", **npz)

    meta = dict(
        model=args.model,
        model_path=args.model_path,
        lens=args.lens,
        lens_sha256=lens_meta["sha256"],
        docs=str(args.docs),
        docs_sha256=sha_file(args.docs),
        n_docs=len(docs),
        max_tokens=args.max_tokens,
        read=read,
        arms=arms,
        store_k=args.store_k,
        doc_ids=doc_ids,
        max_logit_shift=max_logit_shift,
        attach={"neutralized": attach} if attach else {},
        seconds=time.time() - t0,
    )
    (args.out / "capture_meta.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
