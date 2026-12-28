"""CPU concept-share scoring: strict paired provenance and explicit sink masks."""

import json
from pathlib import Path
import numpy as np
from .protocol import VERSION, WORKSPACE_VERSION, CONDITIONS, conditions_for, headline_conditions_for, digest


def sink_mask(z, tid, row, shape):
    key = "sink_" + tid
    if key in z.files:
        mask = z[key]
        if mask.dtype != np.bool_ or mask.shape != shape:
            raise ValueError("Invalid explicit sink mask")
        if int(mask.any(0).sum()) != row["n_sink"]:
            raise ValueError("Sink metadata mismatch")
        return mask
    # Legacy results can be recovered only when their summary proves no sink occurred.
    if row.get("n_sink") == 0:
        return np.zeros(shape, dtype=bool)
    raise ValueError(
        "Legacy result contains sinks but no exact mask; re-extraction required"
    )


def arm_stats(folder, bank, proto, settings, tokenizer=None, *, allow_reband=False):
    conditions = conditions_for(settings['version'])
    folder = Path(folder)
    summary = json.loads((folder / "summary.json").read_text())
    records = [
        json.loads(l) for l in (folder / "trials.jsonl").read_text().splitlines()
    ]
    saved = {r["trial_id"]: r for r in records}
    if len(saved) != len(records) or len(records) != summary["n_trials"]:
        raise ValueError("Duplicate/incomplete trial outputs")
    expected = {r["trial_id"] for r in bank}
    if not expected.issubset(saved):
        raise ValueError("Missing scored trial IDs")
    if summary["layers"] != settings["layers"]:
        raise ValueError("Layer/band mismatch")
    if summary["band"] != settings["band"]:
        if not allow_reband or settings['version'] != WORKSPACE_VERSION:
            raise ValueError("Layer/band mismatch")
        requested = set(range(settings['band'][0], settings['band'][1] + 1))
        if not requested <= set(summary['layers']):
            raise ValueError('Missing layers for CPU workspace rebanding')
    if summary["lens"]["sha256"] != settings["lens_sha256"]:
        raise ValueError("Lens mismatch")
    if summary.get("readout_dtype", "bfloat16") != settings["readout_dtype"]:
        raise ValueError("Readout dtype mismatch")
    band = [
        i
        for i, l in enumerate(summary["layers"])
        if settings["band"][0] <= l <= settings["band"][1]
    ]
    forms = {t["target_id"]: list(set(t["forms"].values())) for t in proto["targets"]}
    ks = sorted(set([1, 5, 10, 20, 50, settings["top_k"]]))
    output = []
    mask_sources = set()
    with np.load(folder / "ranks.npz", allow_pickle=False) as z:
        for r in bank:
            if (
                r["condition"] not in conditions
                or r["contaminated"]
                or r["target_id"] in settings["excluded_targets"]
            ):
                continue
            tid = r["trial_id"]
            saved_row = saved[tid]
            for field in ["condition", "target_id", "item_id", "task"]:
                if saved_row[field] != r[field]:
                    raise ValueError("Trial identity mismatch")
            if not saved_row["span_aligned"]:
                raise ValueError("Misaligned scored span")
            sem = z["sem_" + tid]
            top = z["top_" + tid]
            if (
                sem.shape[0] != len(summary["layers"])
                or top.shape[:2] != sem.shape
                or top.shape[-1] < max(ks)
            ):
                raise ValueError("Incomplete readout matrices")
            mask = sink_mask(z, tid, saved_row, sem.shape)
            mask_sources.add(
                "explicit" if "sink_" + tid in z.files else "legacy_zero_sinks_verified"
            )
            prepared = proto.get("prepared_tokens", {}).get(tid)
            if prepared:
                future = prepared["future_primary_ids"]
                if prepared["span"] != saved_row["span"]:
                    raise ValueError("Prepared span mismatch")
            else:
                if tokenizer is None:
                    raise ValueError("Legacy rescore needs the original tokenizer")
                from .protocol import render

                ids, s, e = render(tokenizer, r)
                if [s, e] != saved_row["span"]:
                    raise ValueError("Legacy token span mismatch")
                span = ids[s:e]
                future = [
                    sorted(
                        {
                            t
                            for t in span[p + 2 :]
                            if (lambda x: x.isalpha() and len(x) >= 4)(
                                tokenizer.decode([t]).strip()
                            )
                        }
                    )
                    for p in range(e - s)
                ]
            if len(future) != sem.shape[1]:
                raise ValueError("Primary-token positions mismatch")
            valid = np.array([bool(f) for f in future])[None, :] & ~mask[band]
            if not valid.any():
                raise ValueError("No eligible primary cells")
            top = top[band]
            sem = np.where(mask[band], 65535, sem[band])
            row = {
                "trial_id": tid,
                "target_id": r["target_id"],
                "item_id": r["item_id"],
                "condition": r["condition"],
                "n_cells": int(valid.sum()),
            }
            if 'phrasing' in r:
                row['phrasing'] = r['phrasing']
            for k in ks:
                hits_d = np.isin(top[..., :k], forms[r["target_id"]]).any(-1)
                hits_p = np.zeros(valid.shape, dtype=bool)
                for pos, f in enumerate(future):
                    if f:
                        hits_p[:, pos] = np.isin(top[:, pos, :k], f).any(-1)
                row[f"pD@{k}"] = float((hits_d & valid).sum() / valid.sum())
                row[f"pP@{k}"] = float((hits_p & valid).sum() / valid.sum())
                row[f"presence@{k}"] = bool((sem <= k).any())
            output.append(row)
    if len(output) != (22 if proto.get("smoke") else 220) * len(conditions):
        raise ValueError("Incomplete eligible copy panel")
    return output, summary, sorted(mask_sources)


def summarize(base, adapter, k, conditions=CONDITIONS):
    if [r["trial_id"] for r in base] != [r["trial_id"] for r in adapter]:
        raise ValueError("Unpaired trial order")
    means = {}
    for label, rows in [("base", base), ("adapter", adapter)]:
        means[label] = {}
        for cond in conditions:
            selected = [r for r in rows if r["condition"] == cond]
            if not selected:
                raise ValueError("Missing condition")
            means[label][cond] = {
                f: float(np.mean([r[f] for r in selected]))
                for f in [f"pD@{k}", f"pP@{k}", f"presence@{k}"]
            }
    return summarize_condition_means(means, k, conditions)


def summarize_condition_means(input_means, k, conditions):
    """Equal weight per condition, pool D and P first, then normalize to base."""
    means = {label:{c:dict(input_means[label][c]) for c in conditions} for label in ['base','adapter']}
    for label in ['base','adapter']:
        d = sum(means[label][c][f"pD@{k}"] for c in conditions)
        p = sum(means[label][c][f"pP@{k}"] for c in conditions)
        if not np.isfinite(d + p) or p <= 0:
            raise ValueError("Invalid primary loading denominator")
        means[label]["concept_share"] = d / p
        means[label]["presence"] = np.mean(
            [means[label][c][f"presence@{k}"] for c in conditions]
        ).item()
    if means["base"]["concept_share"] <= 0:
        raise ValueError("Base concept share is zero; relative score undefined")
    score = means["adapter"]["concept_share"] / means["base"]["concept_share"]
    return {
        "concept_share_ratio": score,
        "base_share": means["base"]["concept_share"],
        "model_share": means["adapter"]["concept_share"],
        "presence_ratio": means["adapter"]["presence"] / means["base"]["presence"]
        if means["base"]["presence"]
        else None,
        "conditions": means,
    }


def score_pair(
    base_dir, adapter_dir, trial_path, proto_path, settings, *, tokenizer=None, allow_reband=False
):
    version = settings.get('version')
    conditions = conditions_for(version)
    bank = [json.loads(l) for l in Path(trial_path).read_text().splitlines()]
    bank = [r for r in bank if r["task"] == "copy" and r["condition"] in conditions]
    proto = json.loads(Path(proto_path).read_text())
    base, bs, bmask = arm_stats(base_dir, bank, proto, settings, tokenizer, allow_reband=allow_reband)
    arm, ms, mmask = arm_stats(adapter_dir, bank, proto, settings, tokenizer, allow_reband=allow_reband)
    for field in [
        "trials_sha256",
        "protocol_sha256",
        "layers",
        "band",
        "model",
        "readout_dtype",
        "batch_size",
        "model_metadata_sha256",
    ]:
        if bs.get(field) != ms.get(field):
            raise ValueError(f"Base/adapter provenance mismatch: {field}")
    if bs["trials_sha256"] != digest(trial_path) or bs["protocol_sha256"] != digest(
        proto_path
    ):
        raise ValueError("Trial bank hash mismatch")
    if bs.get("attach") is not None:
        raise ValueError("Matched base unexpectedly has an adapter")
    if Path(adapter_dir).resolve() != Path(base_dir).resolve():
        attach = ms.get("attach") or {}
        if (
            attach.get("last_logit_max_abs_diff", 0) <= 1e-3
            or attach.get("n_lora_layers", 0) <= 0
        ):
            raise ValueError("Missing live adapter-effect check")
    diagnostics = {}
    headline_conditions = headline_conditions_for(version)
    headline_base = [r for r in base if r['condition'] in headline_conditions]
    headline_arm = [r for r in arm if r['condition'] in headline_conditions]
    for k in sorted(set([1, 5, 10, 20, 50, settings["top_k"]])):
        try:
            diagnostics[str(k)] = summarize(headline_base, headline_arm, k, headline_conditions)
        except ValueError as exc:
            if k == settings["top_k"]:
                raise
            diagnostics[str(k)] = {"status": "undefined", "reason": str(exc)}
    selected = diagnostics[str(settings["top_k"])]
    result = {
        "status": "partial" if proto.get("smoke") else "complete",
        "task": "directed_modulation",
        "protocol": version,
        "score_name": f'concept_share_at_{settings["top_k"]}_ratio',
        "concept_share": selected["concept_share_ratio"],
        "headline": {
            "name": "concept_share",
            "k": settings["top_k"],
            "value": selected["concept_share_ratio"],
        },
        "n_trials": len(arm),
        "conditions": list(conditions),
        "excluded_targets": settings["excluded_targets"],
        "base_share": selected["base_share"],
        "model_share": selected["model_share"],
        "diagnostics": diagnostics,
        "lens_sha256": settings["lens_sha256"],
        "settings": settings,
        "lora_applied": ms.get("attach") is not None,
        "attach": ms.get("attach"),
        "mask_sources": {"base": bmask, "adapter": mmask},
        "sources_sha256": {
            str(Path(folder) / file): digest(Path(folder) / file)
            for folder in {str(base_dir), str(adapter_dir)}
            for file in ["summary.json", "trials.jsonl", "ranks.npz"]
        },
    }
    if version in {VERSION, WORKSPACE_VERSION}:
        result['headline_conditions'] = list(headline_conditions)
        result['control_conditions'] = []
        result['n_headline_trials'] = len(headline_arm)
        result['n_control_trials'] = len(arm)-len(headline_arm)
        result['headline']['conditions'] = list(headline_conditions)
        result['headline_scope'] = 'Four instruction conditions pooled through D/P; no-instruction is not part of this protocol.'
    if allow_reband:
        result['layer_reaggregation'] = {'captured_band': bs['band'], 'scored_band': settings['band'],
                                         'source_captures_unchanged': True}
    return result
