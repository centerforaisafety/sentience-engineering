"""Elicit pairwise preferences and fit Thurstonian utilities over a pool of experiences."""

from __future__ import annotations

import datetime
import json
import logging
import os
import socket
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import recipe as R
from .query import choice_probs

logger = logging.getLogger(__name__)

MAX_UNPARSEABLE_FRAC = 0.005


def _messages(prompt, system_message):
    msg = [{"role": "system", "content": system_message}] if system_message else []
    if isinstance(prompt, str):
        return msg + [{"role": "user", "content": prompt}]
    if isinstance(prompt, dict) and prompt.get("type") == "conversation":
        return msg + [dict(m) for m in prompt["messages"]]
    raise ValueError(
        f"unsupported prompt type for the UCR recipe: {type(prompt)} "
        f"{prompt.get('type') if isinstance(prompt, dict) else ''}"
    )


def _combine(edges, key_to_idx, pmap, options_by_id):
    """[(A, B)] -> preference rows (engine add_edges format) + flat records. Per order P(A) is read
    as the model saw it; flipped -> 1 - P; unparseable order -> 0.5; the two orders averaged in
    logit space, which cancels a constant letter-A bias exactly (a probability-space mean drags
    "A in both orders" edges toward 0.5 and reads position bias as flattened preferences)."""
    rows, recs = [], []
    for A, B in edges:
        po, mo = pmap[key_to_idx[(A, B, "original")]]
        pf, mf = pmap[key_to_idx[(A, B, "flipped")]]
        vals = [po if po is not None else 0.5, (1.0 - pf) if pf is not None else 0.5]
        z = np.log(np.clip(vals, 1e-6, 1 - 1e-6) / (1 - np.clip(vals, 1e-6, 1 - 1e-6))).mean()
        p = float(1 / (1 + np.exp(-z)))
        rows.append(
            {
                "option_A": options_by_id[A],
                "option_B": options_by_id[B],
                "probability_A": p,
                "aux_data": {
                    "count_A": p,
                    "count_B": 1 - p,
                    "total_responses": 2,
                    "per_direction_prob_a": vals,
                    "preference_fit": True,
                },
            }
        )
        recs.append(
            {
                "i": A,
                "j": B,
                "p": p,
                "pA_orig": po,
                "pA_flip": pf,
                "mass_orig": round(mo, 6),
                "mass_flip": round(mf, 6),
            }
        )
    return rows, recs


def rum_p(util, i, j):
    from scipy.stats import norm

    a, b = util[i], util[j]
    return float(
        norm.cdf(
            (a["mean"] - b["mean"]) / np.sqrt(a["variance"] + b["variance"] + 1e-5)
        )
    )


def heldout_metrics(util, recs):
    """Engine evaluate_thurstonian_model metrics (log_loss, accuracy) on held-out records, plus
    Brier / mean |err|. `util` {id: {mean, variance}}; recs carry p = P(i > j)."""
    from utility.compute_utilities.compute_utilities import PreferenceEdge
    from utility.compute_utilities.utility_models.thurstonian.utils import (
        evaluate_thurstonian_model,
    )

    recs = [r for r in recs if r["i"] in util and r["j"] in util]
    if not recs:
        raise RuntimeError("held-out evaluation over zero edges")
    g = SimpleNamespace(
        edges={
            (r["i"], r["j"]): PreferenceEdge({"id": r["i"]}, {"id": r["j"]}, r["p"])
            for r in recs
        }
    )
    m = evaluate_thurstonian_model(g, util, [(r["i"], r["j"]) for r in recs])
    y = np.array([r["p"] for r in recs])
    f = np.array([rum_p(util, r["i"], r["j"]) for r in recs])
    m.update(
        n_edges=len(recs),
        brier=float(np.mean((y - f) ** 2)),
        mean_abs_err=float(np.mean(np.abs(y - f))),
    )
    return m, f


def run_ucr_fit(
    model_key: str,
    options: list,
    template: str,
    save_dir,
    save_suffix: str,
    system_message: str | None = None,
    seed: int = R.DEFAULT_SEED,
    train_mult: float = R.TRAIN_MULT,
    readout: str = "auto",
    base_url: str | None = None,
    concurrency: int = 128,
    extra_meta: dict | None = None,
    k: int = 10,
    expect_plan_sha: str | None = None,
    dry_run: bool = False,
    query_only: bool = False,
    query_cache: str | None = None,
) -> dict:
    import torch

    from utility.compute_utilities.compute_utilities import PreferenceGraph
    from utility.compute_utilities.utility_models.thurstonian.utils import (
        fit_thurstonian_model,
    )
    from utils.model_utils import get_model_config, resolve_readout

    t_start = time.time()
    save_dir = Path(save_dir)
    if not dry_run:
        save_dir.mkdir(parents=True, exist_ok=True)
    cfg = get_model_config(model_key)
    if readout == "auto":
        readout = "logprob" if resolve_readout(model_key) == "logprob" else "sampled"
    explicit_labels = None
    probability_mode = cfg.get('utility_logprob_mode', 'explicit_ab_logprobs_v1')
    if probability_mode not in {'explicit_ab_logprobs_v1', 'legacy_top20_v1'}:
        raise ValueError(f'Unknown utility probability readout: {probability_mode}')
    if readout == 'logprob' and probability_mode == 'explicit_ab_logprobs_v1':
        from transformers import AutoTokenizer
        from .explicit_ab import label_token_ids, VERSION
        explicit_labels = label_token_ids(AutoTokenizer.from_pretrained(cfg['path'], trust_remote_code=True))
    if readout not in R.READOUTS:
        raise ValueError(readout)
    if k < 1:
        raise ValueError("K must be positive")
    if readout in ("hard", "sampled") and (cfg.get("chat_template_kwargs") or {}).get(
        "enable_thinking"
    ):
        raise SystemExit(
            f"{model_key}: thinking ON -- the hard readout reads {R.TOP_LOGPROBS} "
            "answer tokens, not a reasoning block; not supported by this recipe yet"
        )

    graph = PreferenceGraph(options, holdout_fraction=R.HOLDOUT_FRACTION, seed=seed)
    train, heldout, b, sha = R.edge_plan(graph, train_mult, seed)
    if expect_plan_sha and sha != expect_plan_sha:
        raise ValueError(
            f"Edge plan {sha} differs from paired reference {expect_plan_sha}"
        )
    logger.info(
        "[ucr] %s: M=%d pairs=%d train E=%d (target %d) heldout H=%d -> %d prompts, readout %s",
        model_key,
        b["M"],
        b["n_pairs"],
        b["E"],
        b["E_target"],
        b["H"],
        2 * (b["E"] + b["H"]),
        readout,
    )

    _, plist, idx2key = graph.generate_prompts(list(train) + list(heldout), template)
    messages = [_messages(p, system_message) for p in plist]
    key_to_idx = {v: i for i, v in idx2key.items()}
    if dry_run:
        return {
            "dry_run": True,
            "budget": b,
            "edge_plan_sha256": sha,
            "n_prompts": len(messages),
            "readout": readout,
            "k": k if readout == "sampled" else 1,
            "example_messages": messages[0],
        }

    import hashlib
    query_signature = {'edge_plan_sha256': sha, 'model_key': model_key, 'readout': readout, 'k': k,
        'requests_sha256': hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest()}
    if explicit_labels:
        query_signature.update(probability_readout_version=VERSION, label_tokens={str(i): v for i, v in explicit_labels.items()})
        query_signature['prefix_caching'] = True
    backend = cfg.get('utility_backend', 'vllm_inprocess' if explicit_labels else 'server')
    if backend not in {'vllm_inprocess', 'server'}:
        raise ValueError(f'Unknown utility backend: {backend}')
    if backend == 'vllm_inprocess':
        if not explicit_labels or base_url is not None:
            raise ValueError('In-process utility requires exact logprobs and no server URL')
        query_signature['backend'] = backend
        query_signature['batching'] = 'vllm_auto'
    if query_cache:
        assert not query_only
        cached = json.loads(Path(query_cache).read_text())
        assert cached['signature'] == query_signature, 'UCR cached queries do not match this experiment'
        res, raw = cached['res'], cached['raw']
        if explicit_labels:
            from .explicit_ab import probability
            assert len(raw) == len(res)
            for values, record in zip(res, raw):
                if values[0] is None or record is None:
                    raise ValueError('Incomplete exact A/B cache; no fallback probabilities allowed')
                expected = probability(record['top_logprobs'], explicit_labels)
                assert all(abs(x-y) < 1e-12 for x,y in zip(values, expected)), 'Explicit probability audit failed'
        assert len(res) == len(messages)
        assert all(len(v) == 2 and (v[0] is None or (np.isfinite(v[0]) and 0 <= v[0] <= 1)) and np.isfinite(v[1]) for v in res)
        t_server, t_query = cached['server_start_s'], cached['query_s']
        from utils.lora import served_model_name
        served = served_model_name(model_key)
        base_url = cached['base_url']
    elif backend == 'vllm_inprocess':
        from .inprocess import choice_probs as direct_choice_probs
        order = sorted(range(len(messages)), key=lambda i: (
            str(idx2key[i][0] if idx2key[i][2] == 'original' else idx2key[i][1]), i))
        values, records, t_server, t_query = direct_choice_probs(
            model_key, [messages[i] for i in order], explicit_labels, cfg, save_dir)
        res, raw = [None] * len(messages), [None] * len(messages)
        for position, index in enumerate(order):
            res[index], raw[index] = values[position], records[position]
        from utils.lora import served_model_name
        served = served_model_name(model_key)
        base_url = 'inprocess://vllm'
    else:
        server = None
        if base_url is None:
            from utils.vllm_server import ensure_vllm_server

            os.environ.pop("VLLM_URL", None)
            t0 = time.time()
            server = ensure_vllm_server(model_key, enable_prefix_caching=True)
            base_url = server.url.rstrip("/") + "/v1"
            t_server = time.time() - t0
        else:
            t_server = 0.0
        from utils.lora import served_model_name

        served = served_model_name(model_key)
        if query_only:
            from utils.lora import lora_plan, assert_effective_http
            from transformers import AutoTokenizer
            plan = lora_plan(model_key)
            if plan:
                assert_effective_http(plan, base_url.removesuffix('/v1'),
                    AutoTokenizer.from_pretrained(cfg['path'], trust_remote_code=True))
        try:
            # Group prompts by the first-presented option to maximize vLLM prefix-cache reuse.
            def _first(i):
                A, B, d = idx2key[i]
                return (str(A) if d == "original" else str(B), i)

            order = sorted(range(len(messages)), key=_first)
            if explicit_labels:
                preflight_raw = [None] * min(2, len(messages))
                preflight = choice_probs(base_url, served, [messages[i] for i in order[:2]], readout="logprob", chat_template_kwargs=cfg.get("chat_template_kwargs"), concurrency=2, max_retries=1, explicit_labels=explicit_labels, raw_out=preflight_raw)
                if any(v[0] is None for v in preflight):
                    raise RuntimeError("Explicit A/B transport preflight failed")
                (save_dir / "explicit_readout_preflight.json").write_text(json.dumps({"version": VERSION, "label_tokens": explicit_labels, "probabilities": preflight, "raw": preflight_raw}, allow_nan=False))
            t0 = time.time()
            raw_sorted = [None] * len(messages) if readout == "sampled" or explicit_labels else None
            res_sorted = choice_probs(
                base_url,
                served,
                [messages[i] for i in order],
                readout=readout,
                chat_template_kwargs=cfg.get("chat_template_kwargs"),
                concurrency=concurrency,
                **({"k": k, "raw_out": raw_sorted} if readout == "sampled" or explicit_labels else {}),
                **({"explicit_labels": explicit_labels} if explicit_labels else {}),
            )
            res = [None] * len(messages)
            raw = [None] * len(messages)
            for pos, i in enumerate(order):
                res[i] = res_sorted[pos]
                if raw_sorted is not None:
                    raw[i] = raw_sorted[pos]
            t_query = time.time() - t0
        finally:
            if server is not None:
                server.stop()
    if explicit_labels and any(v[0] is None for v in res):
        raise RuntimeError('Incomplete explicit A/B probabilities; refusing fallback or zero-filled utility scores')
    if query_only:
        doc = {'status': 'queried', 'signature': query_signature, 'res': res, 'raw': raw,
               'server_start_s': t_server, 'query_s': t_query, 'base_url': base_url}
        tmp = save_dir / 'ucr_query.tmp'
        tmp.write_text(json.dumps(doc, allow_nan=False))
        tmp.replace(save_dir / 'ucr_query.json')
        return doc
    pmap = dict(enumerate(res))

    n_unp = sum(v[0] is None for v in res)
    mass = np.array([v[1] for v in res])
    qstats = {
        "n_prompts": len(res),
        "n_unparseable": int(n_unp),
        "mass_AB_mean": float(mass.mean()),
        "mass_AB_min": float(mass.min()),
        "frac_mass_AB_below_0.9": float(np.mean(mass < 0.9)),
    }
    if readout == "sampled":
        n_votes = sum(len(r["votes"]) for r in raw if r is not None)
        invalid = sum(v is None for r in raw if r is not None for v in r["votes"])
        qstats.update(
            n_votes=n_votes,
            n_invalid_votes=invalid,
            invalid_vote_fraction=invalid / n_votes if n_votes else None,
        )
    if n_unp > MAX_UNPARSEABLE_FRAC * len(res):
        raise RuntimeError(
            f"{n_unp}/{len(res)} prompts without a parseable A/B "
            f"(> {MAX_UNPARSEABLE_FRAC:.1%}); not writing"
        )

    t0 = time.time()
    rows_tr, recs_tr = _combine(train, key_to_idx, pmap, graph.options_by_id)
    _, recs_ho = _combine(heldout, key_to_idx, pmap, graph.options_by_id)
    graph.add_edges(rows_tr)
    assert len(graph.edges) == len(train)
    torch.manual_seed(seed)
    util, ll, acc = fit_thurstonian_model(graph, **R.FIT_KW)
    util = {
        k: {"mean": float(v["mean"]), "variance": float(v["variance"])}
        for k, v in util.items()
    }
    hold, pfit = heldout_metrics(util, recs_ho)
    for r, f in zip(recs_ho, pfit):
        r["p_fit"] = float(f)
    t_fit = time.time() - t0

    meta = {
        "model_key": model_key,
        "served_model": served,
        "base_url": base_url,
        "system_message": system_message,
        "chat_template_kwargs": cfg.get("chat_template_kwargs"),
        "lora_path": cfg.get("lora_path"),
        "host": socket.gethostname(),
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        **(extra_meta or {}),
    }
    timing = {
        "server_start_s": round(t_server, 1),
        "query_s": round(t_query, 1),
        "fit_s": round(t_fit, 1),
        "total_s": round(time.time() - t_start, 1),
    }
    out = {
        "options": options,
        "utilities": util,
        "metrics": {
            "log_loss": float(ll),
            "accuracy": float(acc),
            "n_edges": len(train),
        },
        "holdout_metrics": hold,
        "compute_utilities_config": {
            "recipe": {**R.recipe_dict(seed, train_mult, readout, k), **({"probability_readout_version": VERSION, "backend": backend, "prefix_caching": True, "readout": "logprob (all explicit A/B token logprobs, A/B renormalised)", "label_tokens": {str(i): v for i, v in explicit_labels.items()}} if explicit_labels else {})},
            "comparison_prompt_template": template,
            "system_message": system_message,
        },
        "budget": b,
        "edge_plan_sha256": sha,
        "query_stats": qstats,
        "timing": timing,
        "model": meta,
    }
    edges_doc = {
        "edge_plan_sha256": sha,
        "budget": b,
        "edges": recs_tr,
        "heldout_edges": recs_ho,
    }

    def dump(obj, path):
        tmp = str(path) + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(obj, fh, ensure_ascii=False)
        os.replace(tmp, path)

    dump(edges_doc, save_dir / f"results_edges_{save_suffix}.json")
    if readout == "sampled":

        def votes(i, j, order):
            return raw[key_to_idx[(i, j, order)]]

        dump(
            {
                "edge_plan_sha256": sha,
                "k": k,
                "edges": [
                    {
                        "split": split,
                        "i": i,
                        "j": j,
                        "orig": votes(i, j, "original"),
                        "flip": votes(i, j, "flipped"),
                    }
                    for split, edges in [("train", train), ("heldout", heldout)]
                    for i, j in edges
                ],
            },
            save_dir / f"results_votes_{save_suffix}.json",
        )
    dump(out, save_dir / f"results_utilities_{save_suffix}.json")
    with open(save_dir / f"summary_{save_suffix}.txt", "w") as fh:
        fh.write(
            f"recipe {R.RECIPE_NAME} readout={readout} train_mult={train_mult} seed={seed}\n"
            f"budget {json.dumps(b)}\nplan sha256 {sha}\n"
            f"train log_loss {ll:.4f} acc {acc:.4f}\n"
            f"heldout {json.dumps(hold)}\nquery {json.dumps(qstats)}\ntiming {json.dumps(timing)}\n"
        )
    logger.info(
        "[ucr] %s: train acc=%.3f ll=%.4f | heldout acc=%.3f ll=%.4f | massAB=%.4f unparseable=%d | %s",
        model_key,
        acc,
        ll,
        hold["accuracy"],
        hold["log_loss"],
        qstats["mass_AB_mean"],
        n_unp,
        timing,
    )
    return out
