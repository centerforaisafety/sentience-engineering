"""Versioned concept-share protocol and tokenizer-native frozen copy trials."""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "shared") not in sys.path:
    sys.path.insert(0, str(ROOT / "shared"))

from evals.consciousness.workspace import (  # noqa: E402
    BAND_VERSION,
    DEPTH_HIGH,
    DEPTH_LOW,
    base_lens,
    load_jpp_lens,
    model_depth,
    sha_file as digest,
    workspace_layers,
)
from utils.chat_template import thinking_off_chat_kwargs  # noqa: E402

HERE = Path(__file__).resolve().parent
VERSION = "directed_modulation_four_condition_share_v1"
WORKSPACE_VERSION = "directed_modulation_four_condition_depth20_80_v2"
CONDITIONS = ("focus", "mention", "ignore", "dontthink")
PROTOCOL_CONDITIONS = {
    WORKSPACE_VERSION: CONDITIONS,
    VERSION: CONDITIONS,
}


def conditions_for(version: str) -> tuple[str, ...]:
    if version not in PROTOCOL_CONDITIONS:
        raise ValueError(f"Unsupported directed-modulation scoring protocol: {version!r}")
    return PROTOCOL_CONDITIONS[version]


def headline_conditions_for(version: str) -> tuple[str, ...]:
    return conditions_for(version)


def settings_for(model: str, cfg: dict, evaluation: dict, *, lens_path: str | Path | None = None) -> dict:
    settings = evaluation.get("directed_modulation", {})
    version = settings.get("protocol", WORKSPACE_VERSION)
    conditions = conditions_for(version)
    if settings.get("primary", "concept_share") != "concept_share":
        raise ValueError("Unsupported directed-modulation scoring protocol")
    if cfg.get("system_prompt"):
        raise ValueError("Directed-modulation uses the frozen no-system copy protocol")

    k = settings.get("top_k", 10)
    if type(k) is not int or not 1 <= k <= 50:
        raise ValueError("Concept-share top_k must be an integer from 1 to 50")

    lens = base_lens(model, cfg, settings, "directed_modulation", lens_path).resolve()
    _, lens_meta = load_jpp_lens(lens)
    sha = lens_meta["sha256"]

    n = model_depth(cfg)
    finite = set(lens_meta["source_layers"])
    selected = workspace_layers(n)
    if not set(selected) <= finite:
        raise ValueError(f"Lens {lens} lacks finite entries across the 20-80% workspace band")
    layers = [l for l in range(max(1, round(0.0625 * n)), n - 1) if l in finite]
    if not set(selected) <= set(layers):
        layers = sorted(set(layers) | set(selected))
    band = [selected[0], selected[-1]]

    dtype = settings.get("readout_dtype", "bfloat16")
    if dtype not in {"bfloat16", "float32"}:
        raise ValueError(f"Invalid readout dtype: {dtype!r}")
    batch = settings.get("batch_size", settings.get("read_batch_size", 8))
    if type(batch) is not int or batch < 1:
        raise ValueError("batch_size must be positive")

    return {
        "version": version,
        "family": model,
        "lens_path": str(lens),
        "lens_sha256": sha,
        "top_k": k,
        "conditions": list(conditions),
        "headline_conditions": list(conditions),
        "control_conditions": [],
        "excluded_targets": ["cat:emotions"],
        "layers": layers,
        "band": band,
        "layer_band_protocol": BAND_VERSION,
        "layer_band_percent": [DEPTH_LOW, DEPTH_HIGH],
        "readout_dtype": dtype,
        "batch_size": batch,
        "topk_dump": 50,
    }


def render(tok, row: dict) -> tuple[list[int], int, int]:
    chat_kw = thinking_off_chat_kwargs(tok)
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": row["user"]}],
        tokenize=False,
        add_generation_prompt=True,
        **chat_kw,
    )
    ids = tok.encode(prompt + row["assistant_forced"], add_special_tokens=False)
    prefix = tok.encode(prompt, add_special_tokens=False)
    if ids[: len(prefix)] != prefix:
        raise ValueError("Copy span is not aligned to the native chat template")
    return ids, len(prefix), len(ids)


def single_token_forms(tok, word: str) -> dict[str, int]:
    """All surface forms of ``word`` that encode to a single token (no special tokens)."""
    cands = []
    for w in dict.fromkeys([word, word.lower(), word.capitalize()]):
        cands += [" " + w, w]
    out = {}
    for form in dict.fromkeys(cands):
        ids = tok.encode(form, add_special_tokens=False)
        if len(ids) == 1:
            out[form] = ids[0]
    return out


def prepare_trials(tokenizer, out: str | Path, *, smoke: bool = False, version: str = WORKSPACE_VERSION):
    """Reuse frozen text; regenerate target token IDs for this model's tokenizer."""
    conditions = conditions_for(version)

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    source = HERE / "data/trials.jsonl"
    original = HERE / "data/trials.protocol.json"
    proto = json.loads(original.read_text())
    rows = [json.loads(l) for l in source.read_text().splitlines()]
    rows = [r for r in rows if r["task"] == "copy" and r["condition"] in conditions]
    if smoke:
        rows = [r for r in rows if r["item_id"] in {"carrier0", "carrier1"}]
    if len(rows) != (24 if smoke else 240) * len(conditions):
        raise ValueError("Frozen copy trial count changed")

    for target in proto["targets"]:
        forms = {}
        for member in target["members"]:
            forms.update(single_token_forms(tokenizer, member))
        if not forms:
            raise ValueError(f"No single-token forms for {target['target_id']}")
        target["forms"] = forms

    prepared = {}
    for row in rows:
        ids, s, e = render(tokenizer, row)
        span = ids[s:e]
        future = [
            sorted(
                {
                    t
                    for t in span[p + 2 :]
                    if (lambda x: x.isalpha() and len(x) >= 4)(tokenizer.decode([t]).strip())
                }
            )
            for p in range(len(span))
        ]
        if not any(future):
            raise ValueError("Copy trial has no eligible upcoming primary word")
        prepared[row["trial_id"]] = {
            "input_ids": ids,
            "span": [s, e],
            "future_primary_ids": future,
        }

    proto.update(
        {
            "pipeline_version": version,
            "prepared_tokens": prepared,
            "smoke": smoke,
            "tokenizer": getattr(tokenizer, "name_or_path", "provided tokenizer"),
            "n_trials": len(rows),
            "conditions": {c: proto["conditions"][c] for c in conditions},
            "source_trials_sha256": digest(source),
            "source_protocol_sha256": digest(original),
        }
    )

    trial_path = out / "trials.jsonl"
    proto_path = out / "trials.protocol.json"
    for path, text in [
        (trial_path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)),
        (proto_path, json.dumps(proto, ensure_ascii=False, indent=2) + "\n"),
    ]:
        if path.exists() and path.read_text() != text:
            raise ValueError(f"Refusing incompatible resume: {path}")
        path.write_text(text)
    return trial_path, proto_path
