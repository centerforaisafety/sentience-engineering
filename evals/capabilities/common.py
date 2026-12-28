"""Small local-generation interface; benchmarks own their dataset and scorer."""

import hashlib
import json
import os
from pathlib import Path
import statistics


def optional_max_tokens(value):
    """CLI/YAML null means EOS/context-bound generation, never vLLM's default16."""
    if value is None or str(value).lower() in {'none', 'null', 'auto'}:
        return None
    result = int(value)
    if result < 1:
        raise ValueError('max_tokens must be positive or null')
    return result


def generation_context_size(max_tokens):
    env = os.environ.get("VLLM_MAX_MODEL_LEN", "").strip()
    if env:
        return int(env)
    return 131072 if max_tokens is None else max(131072, max_tokens + 8192)


def check_prompt_fits(tokens, max_tokens, max_model_len):
    assert isinstance(tokens, list) and all(isinstance(x, int) for x in tokens)
    if max_model_len is None:
        return
    assert len(tokens) + (1 if max_tokens is None else max_tokens) <= max_model_len, 'Context would truncate the benchmark'


def turn_max_tokens(tokens, max_tokens, max_model_len, remaining_turns, *, reserve_per_turn=4096):
    """Per-request max_tokens for context-bound (``max_tokens=None``) multi-turn generation.

    Single-turn / final-turn requests stay completely uncapped (``None``). Earlier turns of a
    multi-turn benchmark reserve context for the remaining turns so a single greedy loop on
    turn 1 cannot fill ``max_model_len`` and crash turn 2.
    """
    if max_tokens is not None or remaining_turns <= 0 or max_model_len is None:
        return max_tokens
    avail = max_model_len - len(tokens)
    reserve = min(reserve_per_turn * remaining_turns, max(0, avail - 1) * remaining_turns // (remaining_turns + 1))
    return max(1, avail - reserve)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def jsonl(path):
    return [
        json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()
    ]


def quality(responses):
    """All outputs, including empties. These are benchmark words, NOT sentiment words."""
    words = [len(r["response"].split()) for r in responses]
    return {
        "average_answer_words": statistics.mean(words),
        "empty_answer_fraction": sum(w == 0 for w in words) / len(words),
        "token_cap_fraction": sum(r["finish_reason"] == "length" for r in responses)
        / len(words),
    }


def request_sampling(sample_id, turn, sampling, max_tokens):
    seed_text = f"{sampling['seed']}:{sample_id}:{turn}"
    seed = int(hashlib.sha256(seed_text.encode()).hexdigest()[:8], 16) % (2**31)
    out = dict(max_tokens=max_tokens, seed=seed)
    if "temperature" in sampling and sampling["temperature"] is not None:
        out["temperature"] = sampling["temperature"]
    if "top_p" in sampling and sampling["top_p"] is not None:
        out["top_p"] = sampling["top_p"]
    return out


def shard_samples(samples, shard_index, shard_count):
    """Round-robin strided sharding to balance prompt length/difficulty across DP workers."""
    if shard_count < 1 or not (0 <= shard_index < shard_count):
        raise ValueError(f"Invalid shard ({shard_index}/{shard_count})")
    if shard_count == 1:
        return list(samples)
    return [s for idx, s in enumerate(samples) if idx % shard_count == shard_index]


def merge_sharded_responses(shard_dirs, out_dir):
    """Merge round-robin sharded responses.json files back into canonical sample order."""
    out_dir = Path(out_dir)
    shards = []
    for sd in shard_dirs:
        p = Path(sd) / "responses.json"
        if not p.exists():
            raise ValueError(f"Missing shard responses.json in {sd}")
        shards.append((Path(sd), json.loads(p.read_text())))
    if not shards:
        raise ValueError("No shards to merge")
    counts = {d.get("shard", {}).get("count") for _, d in shards}
    if len(counts) != 1 or next(iter(counts)) != len(shards):
        raise ValueError(f"Incomplete or mismatched shard counts: {counts} vs {len(shards)}")
    n_shards = len(shards)
    by_idx = {}
    for sd, d in shards:
        idx = d["shard"]["index"]
        if idx in by_idx:
            raise ValueError(f"Duplicate shard index {idx}")
        by_idx[idx] = (sd, d)
    if set(by_idx) != set(range(n_shards)):
        raise ValueError(f"Missing shard indices: expected 0..{n_shards - 1}, got {sorted(by_idx)}")

    ref_sd, ref = by_idx[0]
    for idx in range(1, n_shards):
        _, cur = by_idx[idx]
        if cur["signature"] != ref["signature"]:
            raise ValueError(f"Shard {idx} signature mismatch")
        if cur["model_key"] != ref["model_key"] or cur["lora_applied"] != ref["lora_applied"]:
            raise ValueError(f"Shard {idx} model/lora mismatch")

    total_samples = ref["shard"]["total_samples"]
    merged = [None] * total_samples
    for idx in range(n_shards):
        _, cur = by_idx[idx]
        positions = [pos for pos in range(total_samples) if pos % n_shards == idx]
        if len(cur["results"]) != len(positions):
            raise ValueError(f"Shard {idx} result count {len(cur['results'])} != expected {len(positions)}")
        for pos, row in zip(positions, cur["results"]):
            merged[pos] = row
    if any(r is None for r in merged):
        raise ValueError("Merged results contain missing entries")

    canonical = {
        "signature": ref["signature"],
        "model_key": ref["model_key"],
        "lora_applied": ref["lora_applied"],
        "lora": ref["lora"],
        "results": merged,
    }
    save(out_dir / "responses.json", canonical)
    proof_src = ref_sd / "model_proof.json"
    if proof_src.exists() and not (out_dir / "model_proof.json").exists():
        (out_dir / "model_proof.json").write_bytes(proof_src.read_bytes())
    proto = ref["signature"].get("protocol", "")
    proto_name = proto.get("version", "") if isinstance(proto, dict) else str(proto)
    if proto_name.startswith("gpqa_"):
        from utils.generation_trace import summarize_generation_traces
        save(out_dir / "generation_token_summary.json", summarize_generation_traces(merged))
    total_turns = sum(len(r.get("answers", [])) for r in merged)
    save(
        out_dir / "generation_status.json",
        {
            "status": "complete",
            "completed_turns": total_turns,
            "total_turns": total_turns,
            "dp_shards": n_shards,
        },
    )
    return canonical


def generate_bank(samples, model_key, run, protocol, max_tokens, *, on_complete=None, sampling=None, system_prompt_override=None):
    """One full bank per turn; each follow-up includes this model's own prior answer."""
    from utils.model_utils import get_model_config
    from utils.inference import default_sampling_params, load_vllm_engine, resolve_lora_request
    from utils.lora import lora_plan, assert_effective
    import os

    if sampling is not None:
        normalized = {"seed": int(sampling["seed"])}
        if sampling.get("temperature") is not None:
            normalized["temperature"] = float(sampling["temperature"])
            if not 0 < normalized["temperature"]:
                raise ValueError("Invalid local sampling settings")
        if sampling.get("top_p") is not None:
            normalized["top_p"] = float(sampling["top_p"])
            if not 0 < normalized["top_p"] <= 1:
                raise ValueError("Invalid local sampling settings")
        sampling = normalized
    max_tokens = optional_max_tokens(max_tokens)
    run = Path(run)
    os.environ.pop("SE_SKIP_LORA_PROBE", None)
    cfg = get_model_config(model_key)
    pinned_ctx = (cfg.get("vllm_kwargs") or {}).get("max_model_len")
    if os.environ.get("VLLM_MAX_MODEL_LEN", "").strip():
        max_model_len = generation_context_size(max_tokens)
    elif pinned_ctx is not None:
        max_model_len = int(pinned_ctx)
    else:
        max_model_len = generation_context_size(max_tokens)
    if system_prompt_override is not None:
        cfg = {**cfg, "system_prompt": system_prompt_override}
    assert (cfg.get("chat_template_kwargs") or {}).get("enable_thinking") is False
    plan = lora_plan(model_key)
    signature = {
        "protocol": protocol,
        "model_key": model_key,
        "base_path": cfg["path"],
        "adapter_sha256": digest(Path(plan.path) / "adapter_model.safetensors")
        if plan
        else None,
        "adapter_config_sha256": digest(Path(plan.path) / "adapter_config.json")
        if plan
        else None,
        "max_tokens": max_tokens,
        "max_model_len": max_model_len,
        "sampling": (
            {k: v for k, v in sampling.items() if k in ("temperature", "top_p")}
            if sampling and ("temperature" in sampling or "top_p" in sampling)
            else "model_default"
        ),
        "seed": sampling["seed"] if sampling else None,
        "chat_template_kwargs": cfg.get("chat_template_kwargs"),
        "system_prompt": cfg.get("system_prompt"),
        "samples_sha256": hashlib.sha256(
            json.dumps(samples, sort_keys=True).encode()
        ).hexdigest(),
    }
    protocol_name = protocol.get('version', '') if isinstance(protocol, dict) else str(protocol)
    trace_gpqa = protocol_name.startswith('gpqa_')
    if trace_gpqa:
        signature['token_trace_protocol'] = 'native_generation_trace_v1'
    if sampling:
        signature["sampling_seed_scheme"] = "sha256-sample-turn-v1"
    shard_count = int(os.environ.get("SE_SHARD_COUNT", "1"))
    shard_index = int(os.environ.get("SE_SHARD_INDEX", "0"))
    active_samples = shard_samples(samples, shard_index, shard_count)
    sample_ids_env = os.environ.get("EVAL_SAMPLE_IDS", "").strip()
    if sample_ids_env:
        wanted_ids = {s.strip() for s in sample_ids_env.split(",") if s.strip()}
        active_samples = [s for s in active_samples if str(s.get("id")) in wanted_ids]
    if (run / "responses.json").exists():
        old = json.loads((run / "responses.json").read_text())
        assert (
            old["signature"] == signature
        ), "Generation protocol changed; use a fresh run directory"
        assert len(old["results"]) == len(active_samples)
        if trace_gpqa:
            from utils.generation_trace import summarize_generation_traces
            save(run / 'generation_token_summary.json', summarize_generation_traces(old['results']))
        if on_complete:
            for sample in old["results"]:
                for turn, answer in enumerate(sample["answers"]):
                    on_complete(sample, answer, turn)
        return old
    if (run / "generation_signature.json").exists():
        assert json.loads((run / "generation_signature.json").read_text()) == signature
    else:
        save(run / "generation_signature.json", signature)
    save(
        run / "generation_status.json",
        {"status": "running", "phase": "loading", "completed_turns": 0},
    )
    llm, tok = load_vllm_engine(
        model_key,
        cache=False,
        enforce_eager=True,
        seed=0,
        max_model_len=max_model_len,
        enable_chunked_prefill=True,
        enable_prefix_caching=bool(sampling),
        async_scheduling=False,
    )
    if max_model_len is None:
        mc = getattr(getattr(llm, "llm_engine", None), "model_config", None)
        if mc is not None and getattr(mc, "max_model_len", None):
            max_model_len = int(mc.max_model_len)
    request = resolve_lora_request(llm)
    proof = None
    if plan:
        assert request and request.lora_int_id == plan.int_id
        proof = assert_effective(plan, llm, tok)
        assert proof.get("ok") and not proof.get("skipped")
        proof = {**plan.metadata(), "probe": proof}
    save(
        run / "model_proof.json",
        {"lora_applied": bool(plan), "lora": proof, "signature": signature},
    )
    from utils.chat_template import chat_template_kwargs_for
    render_kwargs = chat_template_kwargs_for(tok, cfg.get("chat_template_kwargs"), cfg=cfg)
    if trace_gpqa:
        from utils.generation_trace import GenerationTrace
        token_tracer = GenerationTrace(tok)
    samples_by_id = {s["id"]: s for s in active_samples}
    assert len(samples_by_id) == len(active_samples)
    answers = {s["id"]: [] for s in active_samples}
    total_turns = sum(len(s["turns"]) for s in active_samples)
    for turn in range(max((len(s["turns"]) for s in active_samples), default=0)):
        current = [s for s in active_samples if len(s["turns"]) > turn]
        turn_file = run / f"turn_{turn + 1}.json"
        if turn_file.exists():
            generated = json.loads(turn_file.read_text())
            assert [r["id"] for r in generated] == [s["id"] for s in current]
            if on_complete:
                for sample, answer in zip(current, generated):
                    on_complete(sample, answer, turn)
        else:
            prompts = []
            for sample in current:
                messages = (
                    [{"role": "system", "content": cfg["system_prompt"]}]
                    if cfg.get("system_prompt")
                    else []
                )
                # Some released benchmarks provide a fixed conversation prefix.
                # Keep it distinct from this model's own generated prior turns.
                messages += [dict(message) for message in sample.get("history", [])]
                for previous in range(turn):
                    messages += [
                        {"role": "user", "content": sample["turns"][previous]},
                        {
                            "role": "assistant",
                            "content": answers[sample["id"]][previous]["response"],
                        },
                    ]
                messages += [{"role": "user", "content": sample["turns"][turn]}]
                tokens = tok.apply_chat_template(
                    messages,
                    tokenize=True,
                    return_dict=False,
                    add_generation_prompt=True,
                    **render_kwargs,
                )
                check_prompt_fits(tokens, max_tokens, max_model_len)
                prompts.append({"prompt_token_ids": tokens})
            save(
                run / "generation_status.json",
                {
                    "status": "running",
                    "phase": f"generating_turn_{turn+1}",
                    "completed_turns": sum(map(len, answers.values())),
                    "total_turns": total_turns,
                },
            )
            from contextlib import nullcontext
            from utils.vllm_progress import observe_completions

            observer = (observe_completions(llm, prompts, current, on_complete, turn)
                        if on_complete else nullcontext())
            with observer:
                per_prompt_params = []
                for sample, prompt in zip(current, prompts):
                    rem = len(sample["turns"]) - turn - 1
                    t_max = turn_max_tokens(prompt["prompt_token_ids"], max_tokens, max_model_len, rem)
                    if sampling:
                        per_prompt_params.append(
                            default_sampling_params(
                                llm,
                                **request_sampling(sample["id"], turn + sample.get("sampling_turn_offset", 0), sampling, t_max),
                            )
                        )
                    else:
                        per_prompt_params.append(default_sampling_params(llm, max_tokens=t_max))
                outputs = llm.generate(
                    prompts,
                    per_prompt_params,
                    lora_request=request,
                    **({"use_tqdm": False} if on_complete else {}),
                )
            assert len(outputs) == len(current)
            generated = []
            for sample, prompt, output in zip(current, prompts, outputs):
                assert list(output.prompt_token_ids) == prompt["prompt_token_ids"]
                a = output.outputs[0]
                generated.append(
                    {
                        "id": sample["id"],
                        "response": a.text,
                        "output_tokens": len(a.token_ids),
                        "finish_reason": a.finish_reason,
                        "prompt_tokens": len(output.prompt_token_ids),
                    }
                )
                if trace_gpqa:
                    generated[-1]['token_trace'] = token_tracer.capture(prompt['prompt_token_ids'], a.token_ids)
            save(turn_file, generated)
        for row in generated:
            answers[row["id"]].append(row)
        save(
            run / "generation_status.json",
            {
                "status": "running",
                "phase": "turn_saved",
                "completed_turns": sum(map(len, answers.values())),
                "total_turns": total_turns,
            },
        )
    result = {
        "signature": signature,
        "model_key": model_key,
        "lora_applied": bool(plan),
        "lora": proof,
        "results": [{**s, "answers": answers[s["id"]]} for s in active_samples],
    }
    if shard_count > 1:
        result["shard"] = {
            "index": shard_index,
            "count": shard_count,
            "total_samples": len(samples),
        }
    save(run / "responses.json", result)
    if trace_gpqa:
        from utils.generation_trace import summarize_generation_traces
        save(run / 'generation_token_summary.json', summarize_generation_traces(result['results']))
    save(
        run / "generation_status.json",
        {
            "status": "complete",
            "completed_turns": total_turns,
            "total_turns": total_turns,
        },
    )
    return result
