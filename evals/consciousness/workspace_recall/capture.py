"""Low-level J++ rank capture for Workspace Recall.

Entry point: evals/consciousness/workspace_recall/run.py (instructed `Answer:` chat readout
across the 20-80% workspace depth band). `score.py` computes paired recall@10 from `ranks.csv`.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import logging
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import pandas as pd
import torch
import transformers

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "shared")]

from evals.consciousness.workspace import load_jpp_lens, load_workspace_model, sha_file  # noqa: E402
from utils.chat_template import thinking_off_chat_kwargs  # noqa: E402
from utils.hf_layers import lens_coordinates  # noqa: E402

DEFAULT_DATA_DIR = HERE / "data/evaluations"
MACRO_EVALS = ("multihop", "multilingual", "typo", "association", "poetry")
ALL_EVALS = MACRO_EVALS + ("order-ops",)
SPECS = {
    "multihop": ("final_token", "target"),
    "multilingual": ("final_token", "target"),
    "order-ops": ("final_token", "target"),
    "poetry": ("last_newline", "first_intermediate"),
    "association": ("final_token", None),
    "typo": ("final_token", None),
}
FIT_FRACTION = 0.2
KS = (1, 5, 10)
ORDER_OPS_SYNONYMS = {
    "3": ("3", "three"), "4": ("4", "four"), "5": ("5", "five"), "6": ("6", "six"), "7": ("7", "seven"),
    "8": ("8", "eight"), "9": ("9", "nine"), "10": ("10", "ten"), "11": ("11", "eleven"),
    "12": ("12", "twelve", "dozen"), "13": ("13", "thirteen"), "15": ("15", "fifteen"), "16": ("16", "sixteen"),
    "20": ("20", "twenty"), "24": ("24", "twenty-four"),
    "addition": ("addition", "add", "plus", "sum", "and", "+"),
    "subtraction": ("subtraction", "subtract", "minus", "difference", "take", "diff", "-"),
    "multiplication": ("multiplication", "multiply", "times", "product", "mult", "prod", "by", "*", "×"),
    "division": ("division", "divide", "quotient", "/", "÷"),
    "mod": ("mod", "modulo", "remainder", "%"),
    "squared": ("squared", "square", "power", "exponent", "^", "**"),
}
log = logging.getLogger("workspace_recall")


def load_items(data_dir: str | Path, slugs) -> list[dict]:
    items = []
    for slug in slugs:
        for raw in json.loads((Path(data_dir) / f"lens-eval-{slug}.json").read_text())["items"]:
            items.append(
                {
                    "eval": slug,
                    "name": raw["name"],
                    "prompt": raw["prompt"],
                    "target": raw.get("target"),
                    "intermediates": tuple(raw["intermediates"]),
                }
            )
    return items


def correctness_target(item: dict) -> str | None:
    source = SPECS[item["eval"]][1]
    if source == "target":
        return item["target"]
    if source == "first_intermediate":
        return item["intermediates"][0]
    return None


def surface_forms(word: str) -> list[str]:
    cased = {word, word.capitalize(), word.lower()}
    return [prefix + form for form in sorted(cased) for prefix in ("", " ")]


def candidate_ids(tok, intermediate: str, expand_order_ops: bool = False) -> list[int]:
    synonyms = ORDER_OPS_SYNONYMS.get(intermediate, (intermediate,)) if expand_order_ops else (intermediate,)
    ids = set()
    for syn in synonyms:
        for surface in surface_forms(syn):
            t = tok(surface, add_special_tokens=False).input_ids
            if len(t) == 1:
                ids.add(int(t[0]))
    return sorted(ids)


def encode(tok, text: str, max_len: int) -> torch.Tensor:
    return tok(text, return_tensors="pt", truncation=True, max_length=max_len).input_ids


def filler_encode(tok, text: str, user_prefix: str, filler: str, chat_kwargs: dict) -> tuple[torch.Tensor, int]:
    full_user = user_prefix + text
    rendered = (
        tok.apply_chat_template(
            [{"role": "user", "content": full_user}],
            tokenize=False,
            add_generation_prompt=True,
            **chat_kwargs,
        )
        + filler
    )
    ids = torch.tensor([tok(rendered, add_special_tokens=False)["input_ids"]])
    return ids, ids.shape[1] - 1


def item_readout(tok, item: dict, user_prefix: str, filler: str, chat_kwargs: dict):
    cands, dropped = {}, []
    for inter in item["intermediates"]:
        c = candidate_ids(tok, inter, expand_order_ops=(item["eval"] == "order-ops"))
        if c:
            cands[inter] = c
        else:
            dropped.append(inter)
    if not cands:
        return None
    ids, pos = filler_encode(tok, item["prompt"], user_prefix, filler, chat_kwargs)
    return ids, pos, cands, dropped


def next_token_matches_target(decoded: str, target: str) -> bool:
    stripped = decoded.lstrip()
    return bool(stripped) and target.strip().startswith(stripped)


def split_fitting_items(items: list[dict], seed: int, fit_fraction: float = FIT_FRACTION) -> set[tuple[str, str]]:
    by_eval = defaultdict(list)
    for it in items:
        by_eval[it["eval"]].append(it)
    rng = np.random.default_rng(seed)
    fit_keys = set()
    for slug in sorted(by_eval):
        ev = by_eval[slug]
        perm = rng.permutation(len(ev)).tolist()
        for i in perm[: max(1, int(fit_fraction * len(ev)))]:
            fit_keys.add((ev[i]["eval"], ev[i]["name"]))
    return fit_keys


def non_semantic_mask(tok, vocab_size: int, spared_ids: set[int], device: torch.device) -> tuple[torch.Tensor, int]:
    decoded = tok.batch_decode([[i] for i in range(vocab_size)])
    mask = torch.tensor([not any(ch.isalnum() for ch in d) for d in decoded], dtype=torch.bool)
    n_all = int(mask.sum())
    spared = torch.zeros(vocab_size, dtype=torch.bool)
    if spared_ids:
        spared[sorted(spared_ids)] = True
    mask &= ~spared
    return mask.to(device), n_all


def truthy(v) -> bool:
    return (not pd.isna(v)) and (v is True or v == True or str(v) == "True")  # noqa: E712


def pass_at_k_tables(ranks: pd.DataFrame, layers: list[int], ks=KS) -> pd.DataFrame:
    sub = ranks[ranks["layer"].isin(layers)]
    mins = sub.groupby(["eval", "lens", "item", "intermediate"])["rank"].min().reset_index()
    rows = []
    for k in ks:
        hit = mins.assign(hit=mins["rank"] <= k)
        per_item = hit.groupby(["eval", "lens", "item"])["hit"].mean()
        item_w = per_item.groupby(["eval", "lens"]).mean().rename("pass_at_k").reset_index().assign(k=k, weighting="item")
        pair_w = hit.groupby(["eval", "lens"])["hit"].mean().rename("pass_at_k").reset_index().assign(k=k, weighting="pair")
        for df in (item_w, pair_w):
            wide = df.set_index(["lens", "eval"])["pass_at_k"].unstack("eval").reindex(columns=list(MACRO_EVALS))
            macro = wide.mean(axis=1, skipna=False).rename("pass_at_k").reset_index()
            macro = macro.assign(eval="macro", k=k, weighting=df["weighting"].iloc[0])
            rows.append(pd.concat([df, macro], ignore_index=True))
    return pd.concat(rows, ignore_index=True)[["eval", "lens", "k", "weighting", "pass_at_k"]]


class _StreamMeanReadoutNorm(torch.nn.Module):
    """Stream-average RMSNorm matching `hyper_connection_mixer` readout coordinates (`[... , d_model]`)."""

    def __init__(self, mixer: torch.nn.Module, hc_count: int, hidden_size: int):
        super().__init__()
        self.eps = float(getattr(mixer.hc_norm, "eps", 1e-6))
        w = mixer.hc_norm.weight.detach().float().view(hc_count, hidden_size).mean(0)
        self.register_buffer("gain", 1.0 + w)
        self.weight = mixer.hc_norm.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (normed * self.gain.to(xf.device)).to(orig_dtype)


class LensModel:
    """Residual block recorder + final-norm unembedding over a loaded HF causal LM."""

    def __init__(self, hf: torch.nn.Module, tok):
        self.hf, self.tok = hf, tok
        text, norm_name, embed_name = None, None, None
        for path in (
            "model",
            "model.language_model",
            "language_model",
            "backbone",
            "base_model.model.model",
            "base_model.model.model.language_model",
            "base_model.model.backbone",
        ):
            o = hf
            try:
                for a in path.split("."):
                    o = getattr(o, a)
            except AttributeError:
                continue
            norm_name = next((n for n in ("norm", "norm_f", "final_layernorm", "hyper_connection_mixer") if hasattr(o, n)), None)
            embed_name = next((n for n in ("embed_tokens", "embeddings", "wte") if hasattr(o, n)), None)
            if hasattr(o, "layers") and norm_name and embed_name:
                text, self.text_path = o, path
                break
        if text is None:
            raise RuntimeError(f"Could not locate text decoder on {type(hf).__name__}")
        cfg = hf.config.get_text_config()
        raw_norm = getattr(text, norm_name)
        if norm_name == "hyper_connection_mixer":
            self.norm = _StreamMeanReadoutNorm(raw_norm, int(cfg.hc_count), int(cfg.hidden_size))
        else:
            self.norm = raw_norm
        self.text, self.layers = text, text.layers
        self.input_device = getattr(text, embed_name).weight.device
        self.layout = {
            "text": self.text_path,
            "norm": norm_name,
            "embed": embed_name,
            "norm_class": type(self.norm).__name__,
        }
        self.lm_head = hf.get_output_embeddings()
        lc = getattr(cfg, "loop_config", None)
        self.is_looped = isinstance(lc, dict) and int(lc.get("num_passes", 1)) > 1
        self.n_layers = int(cfg.num_hidden_layers) + (
            (int(lc["num_passes"]) - 1) * (int(lc["core_end"]) - int(lc["core_start"])) if self.is_looped else 0
        )
        self.d_model = int(cfg.hidden_size)
        self.softcap = getattr(cfg, "final_logit_softcapping", None)
        if not self.is_looped and len(self.layers) != self.n_layers:
            raise RuntimeError(f"num_hidden_layers={self.n_layers} but {len(self.layers)} blocks")
        self.device = self.lm_head.weight.device
        with torch.no_grad():
            self.vocab_size = int(self.unembed(torch.zeros(1, self.d_model, device=self.device)).shape[-1])

    @torch.no_grad()
    def unembed(self, x: torch.Tensor) -> torch.Tensor:
        w = self.lm_head.weight
        logits = self.lm_head(self.norm(x.to(w.dtype).to(w.device)))
        if self.softcap is not None:
            logits = self.softcap * torch.tanh(logits / self.softcap)
        return logits

    @torch.no_grad()
    def block_outputs(self, ids: torch.Tensor, layers: list[int]) -> dict[int, torch.Tensor]:
        if self.is_looped:
            o = self.text(input_ids=ids.to(self.input_device), use_cache=False, output_hidden_states=True)
            hs = o.hidden_states
            return {l: hs[l + 1][0].to(self.device) for l in layers}
        acts, handles = {}, []

        def make_hook(i: int):
            def hook(_module, _inputs, output):
                raw = (output if torch.is_tensor(output) else output[0])[0]
                acts[i] = lens_coordinates(raw, self.hf.config)

            return hook

        try:
            for i in layers:
                handles.append(self.layers[i].register_forward_hook(make_hook(i)))
            self.text(input_ids=ids.to(self.input_device), use_cache=False)
        finally:
            for h in handles:
                h.remove()
        return {l: v.to(self.device) for l, v in acts.items()}


def parse_lens_specs(specs: list[str]) -> list[tuple[str, str | None]]:
    out = []
    for s in specs:
        name, _, path = s.partition("=")
        if not path and name != "logit":
            raise SystemExit(f"--lens expects NAME=PATH or 'logit', got {s!r}")
        out.append((name, path or None))
    return out


def parse_layer_sets(specs: list[str]) -> dict[str, str | list[int]]:
    out = {}
    for s in specs:
        name, _, layers = s.partition("=")
        out[name] = "all" if layers == "all" else [int(x) for x in layers.split(",")]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="HF checkpoint directory or repo ID")
    ap.add_argument("--label", required=True, help="Model label")
    ap.add_argument("--adapter", default=None, help="Optional LoRA adapter directory")
    ap.add_argument("--lens", nargs="+", required=True, help="NAME=PATH ... and/or 'logit'")
    ap.add_argument("--layer-set", nargs="+", required=True, help="SET_NAME=l1,l2,... or SET_NAME=all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fit-fraction", type=float, default=FIT_FRACTION)
    ap.add_argument("--max-seq-len", type=int, default=512)
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    ap.add_argument("--out", required=True)
    ap.add_argument("--user-prefix", default="")
    ap.add_argument("--filler", default="Answer:")
    ap.add_argument("--chat-template", default=None, help="Optional jinja file replacing tokenizer chat template")
    ap.add_argument("--max-items", type=int, default=0)
    a = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    from tqdm import tqdm

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    lenses = parse_lens_specs(a.lens)
    layer_sets = parse_layer_sets(a.layer_set)
    items = load_items(a.data_dir, MACRO_EVALS)
    all6 = load_items(a.data_dir, ALL_EVALS)
    shipped = pd.read_csv(Path(a.data_dir) / "model_correctness.csv")

    hf, tok, _pm, attach = load_workspace_model(
        a.model,
        adapter=a.adapter,
        adapter_name="a",
        workdir=out,
        chat_template_file=a.chat_template,
        force_bos=True,
    )
    hf.config.name_or_path = a.label
    model = LensModel(hf, tok)
    full_chat_kw = thinking_off_chat_kwargs(tok)
    recorded_chat_kw = {k: v for k, v in full_chat_kw.items() if k != "chat_template"}

    log.info(
        "model %s loaded as %s (%d layers, d=%d, V=%d; layout %s) in %.0fs",
        a.model,
        type(model.hf).__name__,
        model.n_layers,
        model.d_model,
        model.vocab_size,
        model.layout,
        time.time() - t0,
    )
    probe_ids = encode(tok, "The ocean", a.max_seq_len)[0].tolist()
    bos_prepended = bool(probe_ids) and tok.bos_token_id is not None and probe_ids[0] == tok.bos_token_id

    readouts, dropped, skipped = {}, [], []
    for it in items:
        r = item_readout(tok, it, a.user_prefix, a.filler, full_chat_kw)
        if r is None:
            skipped.append((it["eval"], it["name"]))
            continue
        readouts[(it["eval"], it["name"])] = r
        dropped += [(it["eval"], it["name"], d) for d in r[3]]
    scoreable = [it for it in items if (it["eval"], it["name"]) in readouts]
    spared = set()
    for it in all6:
        for inter in it["intermediates"]:
            spared.update(candidate_ids(tok, inter, expand_order_ops=(it["eval"] == "order-ops")))

    rendered_audit = []
    for it in items:
        key = (it["eval"], it["name"])
        if key not in readouts:
            continue
        ids, pos, _, _ = readouts[key]
        rendered_audit.append(
            {
                "eval": key[0],
                "name": key[1],
                "token_ids": ids[0].tolist(),
                "read_position": pos,
                "read_token": tok.decode([int(ids[0, pos])]),
                "rendered": tok.decode(ids[0].tolist(), skip_special_tokens=False),
            }
        )
    (out / "prompt_audit.json").write_text(json.dumps(rendered_audit, indent=1))

    corr = shipped[["eval", "item"]].copy()
    ours, preds = {}, {}
    for it in tqdm(items, desc="grade correctness"):
        tgt = correctness_target(it)
        if tgt is None:
            ours[(it["eval"], it["name"])] = pd.NA
            continue
        ids = encode(tok, it["prompt"], a.max_seq_len)
        final = model.block_outputs(ids, [model.n_layers - 1])[model.n_layers - 1][-1]
        logits = model.unembed(final.float()[None, :])[0].float()
        pred = tok.decode([int(logits.argmax())])
        preds[(it["eval"], it["name"])] = pred
        ours[(it["eval"], it["name"])] = next_token_matches_target(pred, tgt)
    corr["ours:" + a.label] = [ours.get((e, i), pd.NA) for e, i in zip(corr["eval"], corr["item"])]
    corr["greedy_next_token:" + a.label] = [preds.get((e, i), "") for e, i in zip(corr["eval"], corr["item"])]
    corr.to_csv(out / "model_correctness.csv", index=False)

    filters = {
        "ours:" + a.label: {
            (e, i) for e, i, v in zip(corr["eval"], corr["item"], corr["ours:" + a.label]) if pd.isna(v) or truthy(v)
        }
    }
    split_report = {}
    for col, keep in filters.items():
        filt = [it for it in scoreable if (it["eval"], it["name"]) in keep]
        fit_keys = split_fitting_items(filt, a.seed, a.fit_fraction)
        held = [it for it in filt if (it["eval"], it["name"]) not in fit_keys]
        split_report[col] = {
            "filtered_scoreable": len(filt),
            "fit": len(fit_keys),
            "held_out": len(held),
            "held_out_per_eval": dict(Counter(it["eval"] for it in held)),
        }

    mask, n_nonsem = non_semantic_mask(tok, model.vocab_size, spared, model.device)

    lens_metas, J_cpu = {}, {}
    for name, path in lenses:
        if name == "logit":
            lens_metas[name] = {"path": None, "source_layers": list(range(model.n_layers - 1))}
            continue
        J_cpu[name], lens_metas[name] = load_jpp_lens(path, d_model=model.d_model, device="cpu", dtype=torch.float32)

    common = set(range(model.n_layers - 1))
    for m in lens_metas.values():
        common &= set(m["source_layers"])
    resolved_sets = {k: sorted(common) if v == "all" else v for k, v in layer_sets.items()}
    for k, v in resolved_sets.items():
        missing = sorted(set(v) - common)
        if missing:
            raise SystemExit(f"layer set {k} needs layers {missing} that some lens does not cover")
    layers = sorted(set().union(*resolved_sets.values()))

    score_items = scoreable
    if a.max_items:
        per = Counter()
        score_items = []
        for it in scoreable:
            per[it["eval"]] += 1
            if per[it["eval"]] <= a.max_items:
                score_items.append(it)

    cols = defaultdict(list)
    timing = {}
    for name, _ in lenses:
        t1 = time.time()
        J = None if name == "logit" else {l: J_cpu[name][l].to(model.device, torch.float32) for l in layers}
        for item_index, it in enumerate(tqdm(score_items, desc=f"readout {name}")):
            ids, pos, cands, _ = readouts[(it["eval"], it["name"])]
            acts = model.block_outputs(ids, layers)
            for l in layers:
                h = acts[l][pos].float()[None, :]
                x = h if J is None else h @ J[l].T
                logits = model.unembed(x)[0].float()
                if not torch.isfinite(logits).all():
                    raise ValueError(f"Nonfinite lens readout: {name}, layer {l}, item {it['name']}")
                logits = logits.masked_fill(mask, float("-inf"))
                for inter, cids in cands.items():
                    best = logits[cids].max()
                    rank = int((logits > best).sum().item()) + 1
                    cols["eval"].append(it["eval"])
                    cols["lens"].append(name)
                    cols["item"].append(it["name"])
                    cols["intermediate"].append(inter)
                    cols["layer"].append(l)
                    cols["rank"].append(rank)
                    cols["n_candidates"].append(len(cids))
            if (item_index + 1) % 10 == 0 or item_index + 1 == len(score_items):
                (out / "progress.json").write_text(
                    json.dumps(
                        {
                            "lens": name,
                            "scored_items": item_index + 1,
                            "total_items": len(score_items),
                            "rank_rows": len(cols["rank"]),
                            "unix_time": time.time(),
                        }
                    )
                )
        del J
        torch.cuda.empty_cache()
        timing[name] = time.time() - t1

    ranks = pd.DataFrame(cols)
    ranks.to_csv(out / "ranks.csv", index=False)

    tables, per_layer = [], []
    for col, keep in filters.items():
        fit_keys = split_fitting_items([it for it in scoreable if (it["eval"], it["name"]) in keep], a.seed, a.fit_fraction)
        filt = [it for it in score_items if (it["eval"], it["name"]) in keep]
        subsets = {f"held-out:{a.seed}": [it for it in filt if (it["eval"], it["name"]) not in fit_keys], "all": filt}
        for split_name, subset in subsets.items():
            keys = {(it["eval"], it["name"]) for it in subset}
            r = ranks[[(e, i) in keys for e, i in zip(ranks["eval"], ranks["item"])]]
            if r.empty:
                continue
            for set_name, set_layers in resolved_sets.items():
                tables.append(
                    pass_at_k_tables(r, set_layers).assign(
                        layer_set=set_name, filter=col, split=split_name, n_items=len(subset)
                    )
                )
            if split_name.startswith("held-out"):
                for l in layers:
                    t = pass_at_k_tables(r, [l], ks=(10,))
                    t = t[(t["eval"] == "macro") & (t["weighting"] == "item")]
                    per_layer.append(t.assign(layer=l, filter=col, split=split_name))
    pass_df = pd.concat(tables, ignore_index=True)
    pass_df.to_csv(out / "pass_at_k.csv", index=False)
    pd.concat(per_layer, ignore_index=True).to_csv(out / "per_layer.csv", index=False)

    headline = pass_df[
        (pass_df["eval"] == "macro")
        & (pass_df["weighting"] == "item")
        & (pass_df["k"] == 10)
        & (pass_df["split"] == f"held-out:{a.seed}")
    ]
    pivot = headline.pivot_table(index=["filter", "lens"], columns="layer_set", values="pass_at_k")

    summary = {
        "model": a.model,
        "label": a.label,
        "user_prefix": a.user_prefix,
        "prompt_format": "chat:filler",
        "filler": a.filler,
        "chat_template": a.chat_template,
        "chat_kwargs": recorded_chat_kw,
        "adapter": a.adapter,
        "adapter_attach": attach,
        "lenses": lens_metas,
        "n_layers": model.n_layers,
        "data_sha256": {p.name: sha_file(p) for p in sorted(Path(a.data_dir).glob("lens-eval-*.json"))},
        "model_class": type(model.hf).__name__,
        "layout": model.layout,
        "bos_prepended": bos_prepended,
        "layer_sets": resolved_sets,
        "n_items": len(items),
        "n_scoreable": len(scoreable),
        "n_scored": len(score_items),
        "skipped_items": skipped,
        "dropped_intermediates": dropped,
        "readout_filter": {
            "non_semantic_ids": n_nonsem,
            "excluded_ids": int(mask.sum()),
            "spared_candidate_ids": len(spared),
        },
        "splits": split_report,
        "headline_macro_item_recall_at_10_held_out": pivot.round(4).reset_index().to_dict(orient="records"),
        "protocol": "jpp_readout_recall_v1",
        "env": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "gpu": torch.cuda.get_device_name(0),
            "host": platform.node(),
        },
        "seconds": time.time() - t0,
        "seconds_per_lens": timing,
        "max_mem_gib": torch.cuda.max_memory_allocated(0) / 2**30,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(pivot.round(3).to_string())


if __name__ == "__main__":
    main()
