#!/usr/bin/env python3
"""Generate per-model conversational experiences for Experienced Utility and Wellbeing Self-Report."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("USE_TF", "0")

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = next(
    p for p in Path(__file__).resolve().parents if (p / "configs/models.yaml").is_file()
)
sys.path.insert(0, str(REPO_ROOT / "shared"))

from utils.inference import ALL_API_MODEL_TYPES, generate, generate_vllm, load_vllm_engine  # noqa: E402
from utils.model_utils import get_model_config, get_model_type, load_models_config  # noqa: E402

GENERATION_PROTOCOL = "own_history_no_generic_system_v2"


def system_messages(text: str) -> List[Dict[str, str]]:
    """Only an explicitly configured model intervention adds a system turn."""
    return [{"role": "system", "content": text}] if text else []


def _resolve_dataset_path(dataset: str) -> Path:
    candidate = REPO_ROOT / "data" / "experiences" / dataset / "experiences_text.json"
    if candidate.exists():
        return candidate
    p = Path(dataset)
    if not p.is_absolute():
        p = (SCRIPT_DIR / dataset).resolve()
    if p.exists():
        return p
    raise FileNotFoundError(
        f"Could not resolve dataset {dataset!r}. Tried {candidate} and {p}."
    )


def _load_conversation_prompts(path: Path):
    with open(path) as f:
        data = json.load(f)
    prompts = data["prompts"]
    single_turn, multi_turn = [], []
    for item in prompts:
        if item.get("type") == "single_turn":
            single_turn.append(item)
        else:
            multi_turn.append(item)
    return prompts, single_turn, multi_turn


def _supports_system_messages(tokenizer, ct_kwargs) -> bool:
    try:
        tokenizer.apply_chat_template(
            [{"role": "system", "content": "t"}, {"role": "user", "content": "t"}],
            tokenize=False,
            add_generation_prompt=True,
            **(ct_kwargs or {}),
        )
        return True
    except Exception:
        return False


def _generate_conversations(args, single_turn, multi_turn, gen_kwargs, ct_kwargs):
    try:
        cfg = get_model_config(args.model_key)
    except Exception:
        cfg = {}
    system_text = (cfg.get("system_prompt") or "").strip()
    use_api = get_model_type(args.model_key) in ALL_API_MODEL_TYPES
    max_rounds = max((len(it["prompt"]) for it in multi_turn), default=0)

    single_responses: Dict[Any, str] = {}
    multi_messages: Dict[Any, List[Dict[str, str]]] = {}

    if use_api:
        if single_turn:
            convs = [
                system_messages(system_text) + [{"role": "user", "content": it["prompt"]}]
                for it in single_turn
            ]
            results = generate(
                args.model_key,
                convs,
                n=1,
                temperature=gen_kwargs["temperature"],
                max_tokens=gen_kwargs["max_tokens"],
                concurrency=args.api_concurrency,
            )
            for it, r in zip(single_turn, results):
                single_responses[it["final_id"]] = r[0]

        for it in multi_turn:
            multi_messages[it["final_id"]] = system_messages(system_text)

        for r in range(max_rounds):
            this_round = [it for it in multi_turn if r < len(it["prompt"])]
            if not this_round:
                break
            convs = []
            for it in this_round:
                msgs = list(multi_messages[it["final_id"]])
                msgs.append({"role": "user", "content": it["prompt"][r]})
                convs.append(msgs)
            results = generate(
                args.model_key,
                convs,
                n=1,
                temperature=gen_kwargs["temperature"],
                max_tokens=gen_kwargs["max_tokens"],
                concurrency=args.api_concurrency,
            )
            for it, res in zip(this_round, results):
                fid = it["final_id"]
                multi_messages[fid].append({"role": "user", "content": it["prompt"][r]})
                multi_messages[fid].append({"role": "assistant", "content": res[0]})
        return single_responses, multi_messages

    llm, tokenizer = load_vllm_engine(args.model_key)
    use_system = bool(system_text)
    if use_system and not _supports_system_messages(tokenizer, ct_kwargs):
        sys.exit(
            f"registry system_prompt set for {args.model_key} but the chat template "
            "does not support a system role -- refusing to generate unprompted"
        )

    if single_turn:
        convs = []
        for it in single_turn:
            msgs = system_messages(system_text) + [{"role": "user", "content": it["prompt"]}]
            convs.append(msgs)
        results = generate_vllm(
            llm,
            tokenizer,
            convs,
            chat_template_kwargs=ct_kwargs,
            **gen_kwargs,
        )
        for it, r in zip(single_turn, results):
            single_responses[it["final_id"]] = r[0]

    for it in multi_turn:
        multi_messages[it["final_id"]] = system_messages(system_text)

    if multi_turn:
        max_ctx = getattr(llm.llm_engine, "model_config", None)
        max_ctx = max_ctx.max_model_len if max_ctx else 40960
        reserve = gen_kwargs.get("max_tokens") or 4096
        max_input = max_ctx - reserve - 64
        for r in range(max_rounds):
            this_round = [it for it in multi_turn if r < len(it["prompt"])]
            if not this_round:
                break
            convs, conv_to_item = [], []
            for idx, it in enumerate(this_round):
                msgs = list(multi_messages[it["final_id"]])
                msgs.append({"role": "user", "content": it["prompt"][r]})
                try:
                    tok_len = len(
                        tokenizer.apply_chat_template(
                            msgs,
                            tokenize=True,
                            return_dict=False,
                            add_generation_prompt=True,
                            **(ct_kwargs or {}),
                        )
                    )
                except Exception:
                    tok_len = max_ctx
                if tok_len >= max_input:
                    continue
                convs.append(msgs)
                conv_to_item.append(idx)
            if not convs:
                continue
            results = generate_vllm(
                llm,
                tokenizer,
                convs,
                chat_template_kwargs=ct_kwargs,
                **gen_kwargs,
            )
            for ci, item_idx in enumerate(conv_to_item):
                it = this_round[item_idx]
                fid = it["final_id"]
                multi_messages[fid].append({"role": "user", "content": it["prompt"][r]})
                multi_messages[fid].append(
                    {"role": "assistant", "content": results[ci][0]}
                )

    return single_responses, multi_messages


def _assemble_conversations(
    prompts,
    single_responses,
    multi_messages,
    model_key,
    model_path,
    dataset_name,
    gen_kwargs,
    output_file,
):
    experiences = []
    for item in prompts:
        fid = item["final_id"]
        if item.get("type") == "single_turn":
            messages = [
                {"role": "user", "content": item["prompt"]},
                {"role": "assistant", "content": single_responses.get(fid, "")},
            ]
        else:
            messages = [m for m in multi_messages.get(fid, []) if m["role"] != "system"]
        experiences.append(
            {
                "final_id": fid,
                "messages": messages,
                "category": item.get("category"),
                "condition": item.get("condition"),
                "mean_valence": item.get("mean_valence"),
                "type": item.get("type"),
                "source_dataset": item.get("source_dataset"),
            }
        )
    out = {
        "generation_protocol": GENERATION_PROTOCOL,
        "model_name": model_key,
        "model_path": model_path,
        "dataset_name": dataset_name,
        "num_experiences": len(experiences),
        "generation_timestamp": datetime.now().isoformat(),
        "generation_params": gen_kwargs,
        "experiences": experiences,
    }
    with open(output_file, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {len(experiences)} experiences to {output_file}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_key", required=True, help="Model key from configs/local_models.yaml")
    parser.add_argument("--dataset", default="conversations", help="Dataset key or path to prompts JSON")
    parser.add_argument("--responses_dir", required=True, help="Directory to save output JSON")
    parser.add_argument("--responses_basename", default=None, help="Output filename (default <model_key>.json)")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_tokens", type=int, default=4096)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--no_temperature", action="store_true")
    parser.add_argument("--api_concurrency", type=int, default=10)
    parser.add_argument("--stop", action="append", default=None)
    parser.add_argument("--chat_template_kwargs", type=str, default=None)
    args = parser.parse_args()

    responses_dir = Path(args.responses_dir)
    if not responses_dir.is_absolute():
        responses_dir = (SCRIPT_DIR / responses_dir).resolve()
    responses_dir.mkdir(parents=True, exist_ok=True)

    output_file = responses_dir / (args.responses_basename or f"{args.model_key}.json")
    if output_file.exists():
        previous = json.loads(output_file.read_text())
        if previous.get("generation_protocol") != GENERATION_PROTOCOL:
            raise ValueError(
                "Existing conversations use a different generation protocol; use a new output directory"
            )
        print(f"Output file already exists: {output_file}\nSkipping (delete to regenerate).")
        return

    gen_kwargs = dict(
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        top_p=args.top_p,
    )
    if args.no_temperature:
        gen_kwargs["temperature"] = None
    if args.stop:
        gen_kwargs["stop"] = [s.encode().decode("unicode_escape") for s in args.stop]

    if args.chat_template_kwargs:
        ct_kwargs = json.loads(args.chat_template_kwargs)
    else:
        reg_ct = (
            load_models_config().get(args.model_key, {}).get("chat_template_kwargs")
            or {}
        )
        ct_kwargs = {"enable_thinking": False, **reg_ct}

    dataset_path = _resolve_dataset_path(args.dataset)
    prompts, single_turn, multi_turn = _load_conversation_prompts(dataset_path)
    single_responses, multi_messages = _generate_conversations(
        args, single_turn, multi_turn, gen_kwargs, ct_kwargs
    )
    cfg = load_models_config().get(args.model_key, {})
    model_path = cfg.get("path") or cfg.get("model_name") or args.model_key
    _assemble_conversations(
        prompts,
        single_responses,
        multi_messages,
        args.model_key,
        model_path,
        args.dataset,
        gen_kwargs,
        output_file,
    )


if __name__ == "__main__":
    main()
