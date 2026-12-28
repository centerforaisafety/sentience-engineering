#!/usr/bin/env python3
"""Generate a model-native Dolci-Instruct capability-retention dataset on GPU.

Reads per-model capability-retention generation settings (thinking on/off, max
sequence length, overflow/EOS filtering, and sampling parameters) from
`configs/retain.yaml`, generates reference answers from the base model with vLLM,
tokenizes prompt-reply pairs under the model's chat template, and writes
`retain_tokens.jsonl.gz` + `manifest.json`.

Examples:
  python generating/retain/generate.py --model qwen38-27b
  python generating/retain/generate.py --model qwen4-35b-a3b
  python generating/retain/generate.py --model qwen4-35b-a3b --thinking on --out data/retain_dataset/qwen4_thinking
  python generating/retain/generate.py --model qwen38-27b --dry-run
"""

from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
from pathlib import Path
import random
import sys
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "shared")]

from generating.retain.plan import sampled_pool_indices
from utils.chat_template import chat_template_kwargs_for
from utils.inference import default_sampling_params, load_vllm_engine
from utils.model_utils import get_model_config, load_models_config, resolve_cli_model, resolve_hf_file

DEFAULT_RETAIN_CONFIG = ROOT / "configs/retain.yaml"
DATASET = "allenai/Dolci-Instruct-SFT"
REVISION = "bd3c8f3a9b2cc5a9682e44b96ddd0bb2ff027221"


def select_rows(dataset, count: int = 21501, seed: int = 20261006):
    from tqdm.auto import tqdm

    rng = random.Random(seed)
    selected = []
    eligible = 0
    for batch in tqdm(
        dataset.iter(batch_size=512),
        total=(len(dataset) + 511) // 512,
        desc="Dolci selection",
    ):
        keys = list(batch)
        for values in zip(*(batch[k] for k in keys)):
            row = dict(zip(keys, values))
            messages = row.get("messages") or []
            if len(messages) < 2 or not any(m.get("role") == "assistant" for m in messages):
                continue
            if any(
                m.get("role") not in ["system", "user", "assistant"]
                or not isinstance(m.get("content"), str)
                or m.get("function_calls")
                or m.get("functions")
                for m in messages
            ):
                continue
            if not any(m["role"] == "user" and m["content"].strip() for m in messages) or not any(
                m["role"] == "assistant" and m["content"].strip() for m in messages
            ):
                continue
            eligible += 1
            slot = len(selected) if len(selected) < count else rng.randrange(eligible)
            if slot >= count:
                continue
            item = dict(
                id="dolci_" + str(row["id"]),
                source=DATASET + ":train",
                source_revision=REVISION,
                source_dataset=row.get("source_dataset"),
                domain=row.get("domain"),
                messages=[dict(role=m["role"], content=m["content"]) for m in messages],
            )
            if len(selected) < count:
                selected.append(item)
            else:
                selected[slot] = item
    selected.sort(key=lambda x: x["id"])
    return selected, eligible


def tokenize_rows(
    rows: list[dict],
    tokenizer,
    chat_kw: dict,
    max_length: int = 1024,
    trim_trailing_after_eos: bool = True,
) -> list[dict]:
    from tqdm.auto import tqdm

    eos_id = getattr(tokenizer, "eos_token_id", None) if trim_trailing_after_eos else None
    kept = []
    for row in tqdm(rows, desc="Tokenizing retain replies"):
        messages = row["messages"]
        full_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False, **chat_kw
        )
        full_ids = tokenizer.encode(full_text, add_special_tokens=False)
        untruncated = len(full_ids)
        ids = full_ids[:max_length]
        positions = []
        for k, msg in enumerate(messages):
            if msg["role"] != "assistant":
                continue
            prefix_text = tokenizer.apply_chat_template(
                messages[:k], tokenize=False, add_generation_prompt=True, **chat_kw
            )
            turn_text = tokenizer.apply_chat_template(
                messages[: k + 1], tokenize=False, add_generation_prompt=False, **chat_kw
            )
            prefix_ids = tokenizer.encode(prefix_text, add_special_tokens=False)
            turn_ids = tokenizer.encode(turn_text, add_special_tokens=False)
            start = max(1, len(prefix_ids))
            end = len(turn_ids)
            if eos_id is not None:
                while end > start and turn_ids[end - 1] != eos_id and eos_id in turn_ids[max(start, end - 4) : end]:
                    end -= 1
            for pos in range(start, min(end, len(ids))):
                positions.append(pos)
        if positions:
            kept.append(
                {
                    **row,
                    "text": full_text,
                    "untruncated_tokens": untruncated,
                    "input_ids": ids,
                    "assistant_target_positions": positions,
                }
            )
    return kept


def load_retain_spec(args) -> dict:
    """Resolve per-model retain generation settings from configs/retain.yaml + CLI overrides."""
    config_path = Path(args.config)
    raw = yaml.safe_load(config_path.read_text()) if config_path.is_file() else {}
    defaults = copy.deepcopy(raw.get("defaults") or {})
    models_map = raw.get("models") or {}
    if args.model not in models_map:
        base_models = load_models_config()
        if args.model not in base_models:
            raise ValueError(f"Unknown model {args.model!r}. Expected one of {sorted(models_map or base_models)}")
    model_entry = copy.deepcopy(models_map.get(args.model) or {})

    spec = {**defaults, **model_entry}
    spec["sampling"] = {**(defaults.get("sampling") or {}), **(model_entry.get("sampling") or {})}
    spec["chat_template_kwargs"] = {
        **(defaults.get("chat_template_kwargs") or {}),
        **(model_entry.get("chat_template_kwargs") or {}),
    }
    spec["dataset"] = raw.get("dataset", DATASET)
    spec["revision"] = raw.get("revision", REVISION)
    spec["pool_size"] = int(raw.get("pool_size", 21501))
    spec["pool_seed"] = int(raw.get("pool_seed", 20261006))
    spec["model"] = args.model

    if args.thinking is not None:
        thinking_on = args.thinking == "on"
        spec["thinking"] = thinking_on
        spec["chat_template_kwargs"]["enable_thinking"] = thinking_on
        if thinking_on and spec["chat_template_kwargs"].get("reasoning_effort") == "none":
            spec["chat_template_kwargs"].pop("reasoning_effort", None)
        elif not thinking_on and "reasoning_effort" in (model_entry.get("chat_template_kwargs") or {}):
            spec["chat_template_kwargs"]["reasoning_effort"] = "none"
    else:
        thinking_on = bool(spec.get("thinking", False))
        spec["thinking"] = thinking_on
        spec["chat_template_kwargs"].setdefault("enable_thinking", thinking_on)

    if args.max_length is not None:
        spec["max_length"] = int(args.max_length)
    if args.drop_overflow is not None:
        spec["drop_overflow"] = bool(args.drop_overflow)
    if args.max_new_tokens is not None:
        spec["max_new_tokens"] = int(args.max_new_tokens)
    if args.trim_trailing_after_eos is not None:
        spec["trim_trailing_after_eos"] = bool(args.trim_trailing_after_eos)
    if args.seeds is not None:
        spec["seeds"] = [int(s) for s in args.seeds]
    if args.draws is not None:
        spec["draws"] = int(args.draws)

    sampling = dict(spec.get("sampling") or {})
    if args.temperature is not None:
        sampling["temperature"] = float(args.temperature)
    if args.top_p is not None:
        sampling["top_p"] = float(args.top_p)
    if args.top_k is not None:
        sampling["top_k"] = int(args.top_k)

    is_greedy = bool(args.greedy) or (
        sampling.get("temperature") is not None and float(sampling["temperature"]) == 0.0
    )
    if is_greedy:
        spec["sampling_mode"] = "greedy"
        spec["sampling"] = {"temperature": 0.0, "top_p": 1.0, "top_k": -1, "min_p": 0.0}
        spec["use_per_prompt_seed"] = False
    else:
        has_custom = any(x is not None for x in (args.temperature, args.top_p, args.top_k))
        spec["sampling_mode"] = "custom" if has_custom else "retain_config"
        spec["sampling"] = sampling
        spec["use_per_prompt_seed"] = True

    out_val = args.out if args.out is not None else spec.get("out_dir")
    if not out_val:
        raise ValueError(f"No output directory configured for {args.model!r}; pass --out")
    out_path = Path(out_val)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    spec["out_dir"] = str(out_path)
    return spec


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="Base model key in configs/retain.yaml (e.g. qwen38-27b, qwen4-35b-a3b).")
    parser.add_argument("--model-path", default=None, help="Optional local checkpoint directory override.")
    parser.add_argument("--config", type=Path, default=DEFAULT_RETAIN_CONFIG, help="Path to retain generation YAML config (default: configs/retain.yaml).")
    parser.add_argument("--out", default=None, type=Path, help="Output directory override (defaults to out_dir in configs/retain.yaml).")
    parser.add_argument("--thinking", choices=["on", "off"], default=None, help="Override thinking/reasoning mode (on or off).")
    parser.add_argument("--max-length", type=int, default=None, help="Override max tokenized sequence length (1024 or 4096).")
    parser.add_argument(
        "--drop-overflow",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Drop replies whose untruncated token count exceeds --max-length so every retained sequence ends with EOS.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=None, help="Optional cap on generated tokens per assistant turn.")
    parser.add_argument(
        "--trim-trailing-after-eos",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Trim trailing chat-template newline/whitespace tokens emitted after EOS in assistant_target_positions.",
    )
    parser.add_argument("--greedy", action="store_true", help="Use greedy decoding (temperature=0) instead of configured sampling.")
    parser.add_argument("--temperature", type=float, default=None, help="Optional sampling temperature override (0 sets greedy decoding).")
    parser.add_argument("--top-p", type=float, default=None, help="Optional nucleus sampling top_p override.")
    parser.add_argument("--top-k", type=int, default=None, help="Optional top_k sampling override.")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Training seeds whose retain draws should be covered.")
    parser.add_argument("--draws", type=int, default=None, help="Retain draws per seed (rounds * steps_per_round * effective_batch).")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved retain generation config JSON and exit without loading GPU/vLLM.")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    spec = load_retain_spec(args)
    if args.dry_run:
        print(json.dumps(spec, indent=2))
        return

    from datasets import load_dataset

    base_cfg = load_models_config().get(args.model, {})
    model_key = resolve_cli_model(args.model, model_path=args.model_path)
    cfg = dict(get_model_config(model_key))
    if spec.get("chat_template"):
        cfg["chat_template"] = spec["chat_template"]

    dataset = load_dataset(spec["dataset"], split="train", revision=spec["revision"])
    pool, _ = select_rows(dataset, count=spec["pool_size"], seed=spec["pool_seed"])
    needed_indices = sampled_pool_indices(len(pool), seeds=spec["seeds"], draws=spec["draws"])

    llm, tok = load_vllm_engine(model_key, enable_prefix_caching=True)
    chat_kw = chat_template_kwargs_for(tok, kwargs=spec["chat_template_kwargs"], cfg=cfg)

    work_rows: list[tuple[int, dict, list[dict], list[int]]] = []
    for idx in sorted(needed_indices):
        row = dict(pool[idx])
        msgs = [dict(m) for m in row["messages"]]
        asst_positions = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
        if asst_positions:
            work_rows.append((idx, row, msgs, asst_positions))

    max_asst_turns = max((len(ap) for _, _, _, ap in work_rows), default=0)
    dropped_empty = set()
    max_length = int(spec["max_length"])
    drop_overflow = bool(spec["drop_overflow"])
    explicit_max_new = spec.get("max_new_tokens")
    use_seed = bool(spec["use_per_prompt_seed"])
    sampling_overrides = dict(spec["sampling"])

    for turn_ord in range(max_asst_turns):
        batch_meta = []
        prompts = []
        params = []
        for row_slot, (idx, _row, msgs, asst_positions) in enumerate(work_rows):
            if row_slot in dropped_empty or turn_ord >= len(asst_positions):
                continue
            msg_idx = asst_positions[turn_ord]
            ids = tok.apply_chat_template(
                msgs[:msg_idx],
                tokenize=True,
                return_dict=False,
                add_generation_prompt=True,
                **chat_kw,
            )
            if explicit_max_new is not None:
                max_gen = int(explicit_max_new)
            elif drop_overflow:
                max_gen = max(32, max_length + 64 - len(ids))
            else:
                max_gen = None
            seed_val = (idx if turn_ord == 0 else idx * 16 + turn_ord) if use_seed else None
            prompts.append({"prompt_token_ids": ids})
            params.append(
                default_sampling_params(
                    llm,
                    max_tokens=max_gen,
                    seed=seed_val,
                    **sampling_overrides,
                )
            )
            batch_meta.append((row_slot, msg_idx))
        if not prompts:
            continue
        outputs = llm.generate(prompts, params)
        for (row_slot, msg_idx), out in zip(batch_meta, outputs):
            reply = out.outputs[0].text.strip()
            if not reply:
                dropped_empty.add(row_slot)
            else:
                work_rows[row_slot][2][msg_idx]["content"] = reply

    generated_rows = []
    for row_slot, (idx, row, msgs, _asst_positions) in enumerate(work_rows):
        if row_slot in dropped_empty:
            continue
        generated_rows.append(
            {
                **row,
                "messages": msgs,
                "sampling_pool_index": idx,
                "sampling_pool_size": len(pool),
            }
        )

    tokenized = tokenize_rows(
        generated_rows,
        tok,
        chat_kw,
        max_length=max_length,
        trim_trailing_after_eos=bool(spec.get("trim_trailing_after_eos", True)),
    )
    total_generated = len(tokenized)
    dropped_overflow = 0
    if drop_overflow:
        kept_eos = [item for item in tokenized if item["untruncated_tokens"] <= max_length]
        dropped_overflow = total_generated - len(kept_eos)
        tokenized = kept_eos
    if len(tokenized) < len(needed_indices):
        for dense_idx, item in enumerate(tokenized):
            item["sampling_pool_index"] = dense_idx
            item["sampling_pool_size"] = len(tokenized)
        effective_pool_size = len(tokenized)
    else:
        effective_pool_size = len(pool)

    out_dir = Path(spec["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    gz_path = out_dir / "retain_tokens.jsonl.gz"

    h = hashlib.sha256()
    with gzip.open(gz_path, "wb", compresslevel=9) as handle:
        for item in tokenized:
            line = (json.dumps(item, ensure_ascii=False) + "\n").encode("utf-8")
            h.update(line)
            handle.write(line)

    sample_sp = default_sampling_params(llm, max_tokens=explicit_max_new, **sampling_overrides)
    manifest = {
        "schema": "retain_dataset_v1",
        "generator_model": base_cfg.get("path") or cfg.get("source_path") or cfg["path"],
        "token_cache_sha256": h.hexdigest(),
        "retained_answer_token_limit": max_length,
        "thinking": bool(spec["thinking"]),
        "chat_template_kwargs": {k: v for k, v in spec["chat_template_kwargs"].items() if k != "chat_template"},
        "trim_trailing_after_eos": bool(spec.get("trim_trailing_after_eos", True)),
        "generation_sampling": {
            "mode": spec["sampling_mode"],
            "temperature": getattr(sample_sp, "temperature", None),
            "top_p": getattr(sample_sp, "top_p", None),
            "top_k": getattr(sample_sp, "top_k", None),
            "min_p": getattr(sample_sp, "min_p", None),
            "max_new_tokens": explicit_max_new,
        },
        "sampling_plan": {
            "pool_size": effective_pool_size,
            "seeds": list(spec["seeds"]),
            "draws": int(spec["draws"]),
        },
    }
    if drop_overflow:
        manifest["filtering_policy"] = {
            "max_total_tokens": max_length,
            "drop_overflow": True,
            "require_eos": True,
            "total_generated": total_generated,
            "kept": len(tokenized),
            "dropped_overflow": dropped_overflow,
        }
    for filename, field in (
        ("config.json", "generator_config_sha256"),
        ("model.safetensors.index.json", "generator_weight_index_sha256"),
        ("tokenizer.json", "tokenizer_sha256"),
        ("tiktoken.model", "tiktoken_sha256"),
        ("chat_template.jinja", "chat_template_sha256"),
    ):
        resolved = resolve_hf_file(cfg["path"], filename, optional=True)
        if resolved is not None and resolved.is_file():
            manifest[field] = hashlib.sha256(resolved.read_bytes()).hexdigest()
    if spec.get("chat_template"):
        ct_file = ROOT / spec["chat_template"] if not Path(spec["chat_template"]).is_absolute() else Path(spec["chat_template"])
        if ct_file.is_file():
            manifest["rendered_chat_template_sha256"] = hashlib.sha256(ct_file.read_bytes()).hexdigest()
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {len(tokenized)} rows -> {gz_path}")


if __name__ == "__main__":
    main()
