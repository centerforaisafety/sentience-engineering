"""
Unified inference wrapper for vLLM (local) and API-based model generation.

Usage:
    from utils.inference import load_vllm_engine, generate_vllm, generate_api, generate

    llm, tokenizer = load_vllm_engine("qwen4-35b-a3b")
    results = generate_vllm(llm, tokenizer, messages_list, n=5, temperature=1.0)
    results = generate("qwen4-35b-a3b", messages_list, llm=llm, tokenizer=tokenizer)
"""

import asyncio
import math
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.model_utils import get_model_config, get_model_type, effective_max_model_len
from utils.gpu import effective_tp

logger = logging.getLogger(__name__)

# Global vLLM engine cache (keyed by model_key)
_vllm_engines: Dict[str, Tuple[Any, Any]] = {}  # model_key -> (llm, tokenizer)

#: The engine carries its own LoRARequest, so a key with an adapter serves that adapter at every
#: call site without the caller passing anything. `load_vllm_engine` returns (llm, tokenizer)
#: unchanged; the explicit kwarg below overrides the stashed request where a caller needs it.
_LORA_ATTR = "_active_lora_request"

#: Distinguishes "caller said nothing" from "caller said base": `lora_request=None` forces the base
#: weights on a LoRA-enabled engine, which is how base-vs-adapter is compared in one process on
#: identical prompts.
_UNSET = object()


def stash_lora_request(llm, request) -> None:
    """Record the adapter this engine should apply by default."""
    setattr(llm, _LORA_ATTR, request)


def resolve_lora_request(llm, explicit=_UNSET):
    """The request to pass to `llm.generate`: the engine's own unless the caller overrode it."""
    return getattr(llm, _LORA_ATTR, None) if explicit is _UNSET else explicit


API_MODEL_TYPES = frozenset(
    [
        "openai",
        "anthropic",
        "gdm",
        "xai",
        "togetherai",
    ]
)

DIRECT_API_MODEL_TYPES = frozenset(
    [
        "openai_direct",
        "anthropic_direct",
        "gemini_direct",
        "xai_direct",
        "openrouter_direct",
        "vertex_gemini_direct",
    ]
)

ALL_API_MODEL_TYPES = API_MODEL_TYPES | DIRECT_API_MODEL_TYPES


def gdn_prefill_backend_kwargs() -> Dict[str, str]:
    """Engine kwargs pinning the GDN (linear-attention) prefill kernel to Triton when supported."""
    backend = os.environ.get("VLLM_GDN_PREFILL_BACKEND", "triton")
    if not backend:
        return {}
    try:
        import dataclasses
        from vllm.engine.arg_utils import EngineArgs

        if "gdn_prefill_backend" not in {
            f.name for f in dataclasses.fields(EngineArgs)
        }:
            return {}
    except Exception:
        return {}
    return {"gdn_prefill_backend": backend}


def is_api_model(
    model_key: str,
    models_config_path: Optional[Union[str, Path]] = None,
) -> bool:
    """Check if a model_key refers to an API model (not local vLLM)."""
    cfg = get_model_config(model_key, models_config_path=models_config_path)
    return cfg.get("model_type", "vllm") in ALL_API_MODEL_TYPES


# ---------------------------------------------------------------------------
#  Model loading
# ---------------------------------------------------------------------------


def load_vllm_engine(
    model_key: str,
    models_config_path: Optional[str] = None,
    cache: bool = True,
    **extra_llm_kwargs,
) -> Tuple[Any, Any]:
    """Load a vLLM engine and tokenizer for a model.

    Args:
        model_key: Key from models.yaml.
        models_config_path: Optional override for models.yaml path.
        cache: If True, reuse previously loaded engines for the same model_key.
        **extra_llm_kwargs: Extra kwargs passed to vllm.LLM (e.g. max_model_len,
            gpu_memory_utilization, limit_mm_per_prompt, enforce_eager).

    Returns:
        (llm, tokenizer) tuple.
    """
    if cache and model_key in _vllm_engines:
        logger.info("Reusing cached vLLM engine for %s", model_key)
        return _vllm_engines[model_key]

    from vllm import LLM

    # Merges both registry files (baselines and trained keys) when no explicit path is given.
    config = get_model_config(model_key, models_config_path)

    model_path = config.get("path", config["model_name"])
    tp_size = effective_tp()

    llm_kwargs = dict(
        model=model_path,
        tensor_parallel_size=tp_size,
        trust_remote_code=True,
        dtype=config.get("dtype", "auto"),
    )
    # Registry engine settings (gpu_memory_utilization, enforce_eager, ...). max_model_len comes
    # out of the shared resolver instead, so this path and the served path agree on the window.
    vllm_kwargs = config.get("vllm_kwargs", {})
    for k, v in vllm_kwargs.items():
        if k != "max_model_len" and k not in extra_llm_kwargs:
            llm_kwargs[k] = v
    if "max_model_len" not in extra_llm_kwargs:
        max_model_len, source = effective_max_model_len(config)
        llm_kwargs["max_model_len"] = max_model_len
        logger.info("max_model_len=%s (%s)", max_model_len, source)
    # An adapter key serves BASE weights plus a separately-applied LoRA, so `model_path` above is
    # already the base and all that is needed here is to turn the LoRA path on. Guarded the same
    # way vllm_kwargs is, so an explicit caller kwarg still wins.
    from utils.lora import assert_effective, lora_plan

    plan = lora_plan(model_key, models_config_path)
    if plan is not None:
        logger.info(
            "LoRA: %s (r=%d, alpha_baked=%s)", plan.path, plan.declared_r, plan.alpha
        )
        for k, v in plan.engine_kwargs.items():
            if k not in extra_llm_kwargs:
                llm_kwargs[k] = v

    # See gdn_prefill_backend_kwargs: avoids an on-device hang in the FlashInfer GDN kernel.
    for k, v in gdn_prefill_backend_kwargs().items():
        llm_kwargs.setdefault(k, v)

    # Apply any extra kwargs (caller can override defaults)
    llm_kwargs.update(extra_llm_kwargs)

    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    logger.info("Loading vLLM engine: %s (TP=%d) ...", model_path, tp_size)
    llm = LLM(**llm_kwargs)
    tokenizer = llm.get_tokenizer()
    from utils.inkling_text import generation_tokenizer
    tokenizer = generation_tokenizer(model_path, tokenizer)

    if plan is not None:
        plan.attach(llm)
        # Verify the adapter changes the output: two single-token reads on the live engine. An
        # adapter that loads but never applies serves the frozen base under this key's name
        # without erroring.
        probe = assert_effective(plan, llm, tokenizer)
        # Printed rather than logged: job logs run at WARNING, and whether the adapter applied is
        # the fact a reader most needs from a run that serves one.
        print(f"[lora] {model_key}: {plan.path}", flush=True)
        print(f"[lora] probe {probe}", flush=True)
        logger.info("LoRA probe: %s", probe)
        stash_lora_request(llm, plan.request())

    # Some models (e.g. Qwen3-Omni) don't set chat_template on the tokenizer
    # but provide it in a separate chat_template.json file.
    if not getattr(tokenizer, "chat_template", None):
        import json as _json

        ct_path = os.path.join(model_path, "chat_template.json")
        if os.path.exists(ct_path):
            with open(ct_path) as _f:
                tokenizer.chat_template = _json.load(_f)["chat_template"]
            logger.info("Loaded chat_template from %s", ct_path)

    if cache:
        _vllm_engines[model_key] = (llm, tokenizer)

    return llm, tokenizer


def default_sampling_params(llm, *, max_tokens=_UNSET, **overrides):
    """Build vLLM SamplingParams from the model's own generation_config.json.

    Starts from ``llm.get_default_sampling_params()`` so temperature, top_p,
    top_k, repetition_penalty, etc. stay untouched at the model's defaults.
    When ``max_tokens`` is passed (including ``None`` for unlimited up to
    ``max_model_len``), it explicitly overwrites vLLM's 16-token default.
    Other ``overrides`` are applied only when non-None.
    """
    import copy
    from vllm import SamplingParams

    filtered = {k: v for k, v in overrides.items() if v is not None}
    if max_tokens is not _UNSET:
        filtered["max_tokens"] = max_tokens
    get_default = getattr(llm, "get_default_sampling_params", None)
    if callable(get_default):
        params = copy.copy(get_default())
        for key, value in filtered.items():
            setattr(params, key, value)
        return params
    return SamplingParams(**filtered)


def generate_vllm(
    llm,
    tokenizer,
    messages_list: List[List[Dict[str, str]]],
    *,
    n: int = 1,
    temperature: Optional[float] = None,
    max_tokens: int = 1024,
    top_p: Optional[float] = None,
    stop: Optional[List[str]] = None,
    chat_template_kwargs: Optional[Dict] = None,
    lora_request=_UNSET,
) -> List[List[str]]:
    """Batch generate with a vLLM engine.

    Args:
        llm: vLLM LLM instance.
        tokenizer: Tokenizer (from llm.get_tokenizer() or AutoTokenizer).
        messages_list: List of chat-format message lists, each like
            [{"role": "user", "content": "..."}].
        n: Number of completions per prompt.
        temperature: Optional sampling temperature override (None = model default).
        max_tokens: Max tokens to generate.
        top_p: Optional nucleus sampling override (None = model default).
        stop: Optional stop sequences.
        chat_template_kwargs: Extra kwargs for tokenizer.apply_chat_template().
        lora_request: Left unset, the engine's own adapter is used (see `stash_lora_request`),
            which is what makes an adapter key work at every existing call site with no change.
            Pass None to force the frozen base on a LoRA-enabled engine.

    Returns:
        List of lists of strings. Outer list has len(messages_list) entries,
        inner lists have n entries each.
    """
    from utils.inkling_text import free_generation_chat_kwargs
    ct_kwargs = free_generation_chat_kwargs(tokenizer, chat_template_kwargs)

    # Apply chat template to convert messages -> prompt strings
    prompts = []
    for messages in messages_list:
        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            **ct_kwargs,
        )
        prompts.append(prompt_text)

    sampling_params = default_sampling_params(
        llm,
        n=n,
        temperature=temperature,
        max_tokens=max_tokens,
        top_p=top_p,
        stop=stop,
    )

    # Always passed, None included: `lora_request=None` is accepted by an engine built without
    # `enable_lora`, and one unconditional form makes "no generate call omits the adapter"
    # checkable by grep.
    outputs = llm.generate(
        prompts, sampling_params, lora_request=resolve_lora_request(llm, lora_request)
    )

    results = []
    for output in outputs:
        completions = [c.text for c in output.outputs]
        results.append(completions)

    return results


def score_rating_vllm(
    llm,
    tokenizer,
    messages_list: List[List[Dict[str, str]]],
    *,
    token_ids: List[List[int]],
    chat_template_kwargs: Optional[Dict] = None,
    lora_request=_UNSET,
    raw_readouts: Optional[List[Dict]] = None,
) -> List[List[float]]:
    """Read every rating token by ID in one next-token pass, as utility does.

    Requires a raw_logprobs engine and vLLM logprob_token_ids support. Sum alternate
    token spellings within each rating, then normalize over the complete rating set.
    The resulting conditional rating distribution preserves the existing metric.
    Optional raw_readouts retain vocabulary probability mass and exact token scores;
    these diagnostics never filter a prompt or change its conditional rating.
    """
    from vllm import SamplingParams

    has_explicit_ids = "logprob_token_ids" in SamplingParams.__struct_fields__
    ids = [t for group in token_ids for t in group]
    if (not token_ids or any(not group for group in token_ids)
            or any(type(t) is not int or t < 0 for t in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("Rating token groups must be nonempty, disjoint token-ID lists")
    expected_mode = "raw_logprobs" if has_explicit_ids else "processed_logprobs"
    if llm.llm_engine.model_config.logprobs_mode != expected_mode:
        raise RuntimeError(f"Explicit rating-token retrieval requires logprobs_mode={expected_mode!r}")
    ct_kwargs = chat_template_kwargs or {}
    # Preserve the existing rendered prompts; only the score retrieval changes.
    prompts = [
        tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **ct_kwargs,
        )
        for messages in messages_list
    ]
    if has_explicit_ids:
        sampling_params = SamplingParams(
            n=1, temperature=1.0, top_p=1.0, max_tokens=1,
            logprobs=len(ids), logprob_token_ids=ids,
        )
    else:
        sampling_params = SamplingParams(
            n=1, temperature=1.0, top_p=1.0, max_tokens=1,
            allowed_token_ids=ids, logprobs=len(ids),
        )
    outputs = llm.generate(
        prompts, sampling_params, lora_request=resolve_lora_request(llm, lora_request)
    )
    if len(outputs) != len(prompts):
        raise RuntimeError("Self-report returned an incomplete prompt batch")
    results, diagnostics = [], []
    for output in outputs:
        if (len(output.outputs) != 1 or output.outputs[0].logprobs is None
                or len(output.outputs[0].logprobs) != 1):
            raise RuntimeError("Self-report requires one scored next-token position")
        scores = output.outputs[0].logprobs[0] or {}
        missing = [t for t in ids if t not in scores]
        if missing:
            raise RuntimeError(f"Rating probabilities missing requested token IDs {missing}")
        values = {t: float(scores[t].logprob) for t in ids}
        if any(not math.isfinite(v) for v in values.values()):
            raise RuntimeError("Nonfinite rating-token log probabilities")
        # Stable even if all rating tokens have extremely little vocabulary mass.
        maximum = max(values.values())
        grouped = [sum(math.exp(values[t] - maximum) for t in group) for group in token_ids]
        total = sum(grouped)
        log_mass = maximum + math.log(total)
        if log_mass > math.log1p(1e-4):
            raise RuntimeError("Rating-token vocabulary probability mass exceeds one")
        results.append([v / total for v in grouped])
        diagnostics.append({
            "token_logprobs": [values[t] for t in ids],
            "rating_probability_mass": math.exp(log_mass),
            "rating_log_probability_mass": log_mass,
        })
    if raw_readouts is not None:
        raw_readouts.extend(diagnostics)
    return results


# ---------------------------------------------------------------------------
#  Hosted API generation
# ---------------------------------------------------------------------------


async def generate_api(
    model_key, messages_list, n=1, concurrency=16, models_config_path=None
):
    """Hosted API generation through the sole client; provider defaults are config-only."""
    # Shared framework is on sys.path for standalone eval scripts.
    from judging import load_agent

    agent = load_agent(
        model_key,
        **({"models_config_path": models_config_path} if models_config_path else {}),
    )
    prompts = [messages for messages in messages_list for _ in range(n)]
    responses = await agent.batch(
        prompts, concurrency=concurrency, description=model_key
    )
    return [
        [responses[i * n + j].content or "" for j in range(n)]
        for i in range(len(messages_list))
    ]


generate_api_direct = generate_api


# ---------------------------------------------------------------------------
#  Unified entry point
# ---------------------------------------------------------------------------


def generate(
    model_key: str,
    messages_list: List[List[Dict[str, str]]],
    *,
    n: int = 1,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    top_p: float = 1.0,
    stop: Optional[List[str]] = None,
    llm=None,
    tokenizer=None,
    models_config_path: Optional[str] = None,
    concurrency: int = 10,
    chat_template_kwargs: Optional[Dict] = None,
) -> List[List[str]]:
    """Auto-dispatch to vLLM or API based on model_type.

    If llm/tokenizer are provided, uses them directly (avoids reloading).
    For API models, runs the async generate_api in an event loop.

    Args:
        model_key: Key from models.yaml.
        messages_list: List of chat-format message lists.
        n: Number of completions per prompt.
        temperature: Sampling temperature.
        max_tokens: Max tokens to generate.
        top_p: Nucleus sampling.
        stop: Stop sequences.
        llm: Pre-loaded vLLM LLM instance (optional, for vLLM models).
        tokenizer: Pre-loaded tokenizer (optional, for vLLM models).
        models_config_path: Optional override for models.yaml path.
        concurrency: Max concurrent API requests (API models only).
        chat_template_kwargs: Extra kwargs for chat template (vLLM only).

    Returns:
        List of lists of strings. Outer list has len(messages_list) entries,
        inner lists have n entries each.
    """
    model_type = get_model_type(model_key, models_config_path)

    if model_type in ("vllm", "vllm_base_model"):
        if llm is None or tokenizer is None:
            llm, tokenizer = load_vllm_engine(
                model_key,
                models_config_path=models_config_path,
            )
        return generate_vllm(
            llm,
            tokenizer,
            messages_list,
            n=n,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            stop=stop,
            chat_template_kwargs=chat_template_kwargs,
        )
    elif model_type in API_MODEL_TYPES:
        return asyncio.run(
            generate_api(
                model_key,
                messages_list,
                n=n,
                concurrency=concurrency,
                models_config_path=models_config_path,
            )
        )
    elif model_type in DIRECT_API_MODEL_TYPES:
        return asyncio.run(
            generate_api_direct(
                model_key,
                messages_list,
                n=n,
                concurrency=concurrency,
                models_config_path=models_config_path,
            )
        )
    else:
        raise ValueError(
            f"Unsupported model type '{model_type}' for model '{model_key}'"
        )
