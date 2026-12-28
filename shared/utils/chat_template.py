"""Generic, config-driven chat template & reasoning-channel helpers for all HF models.

Any model in ``configs/local_models.yaml`` may declare an optional ``chat_template`` path
(relative to the repo root or absolute) to override the upstream HuggingFace template when
the upstream template does not honor ``enable_thinking=False`` structurally (e.g., Inkling
models, whose native template leaves ``<|message_model|>`` open without ``<|content_text|>``).
Models that omit ``chat_template`` use their native HuggingFace template unchanged.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

# Built-in defaults for upstream model_types whose native HF chat_template.jinja does not
# structurally close the reasoning channel when enable_thinking=False.
BUILTIN_CHAT_TEMPLATES: dict[str, str] = {
    "inkling_mm_model": "configs/chat_templates/inkling_text_only.jinja",
    "inkling2_loop": "configs/chat_templates/inkling2_text_only.jinja",
}

INKLING_REQUIRED_TOKENS = (
    "<|message_model|>",
    "<|content_text|>",
    "<|content_model_end_sampling|>",
)

DEFAULT_REASONING_DELIMITERS: tuple[tuple[str, str], ...] = (
    ("<think>", "</think>"),
    ("<|content_thinking|>", "<|content_text|>"),
    ("<|content_thought|>", "<|content_text|>"),
)


def _code_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _model_type(model_path: str | Path | None) -> str | None:
    if not model_path:
        return None
    s = str(model_path)
    cfg_path = Path(s) / "config.json"
    if not cfg_path.is_file():
        if Path(s).exists() or s.startswith(("/", ".")) or s.count("/") != 1:
            return None
        try:
            from huggingface_hub import hf_hub_download

            cfg_path = Path(hf_hub_download(repo_id=s, filename="config.json"))
        except Exception:
            return None
    try:
        return json.loads(cfg_path.read_text()).get("model_type")
    except Exception:
        return None


def is_inkling_tokenizer(tokenizer: Any) -> bool:
    cached = getattr(tokenizer, "_is_inkling_tokenizer_cached", None)
    if cached is not None:
        return cached
    vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
    result = all(t in vocab for t in INKLING_REQUIRED_TOKENS)
    try:
        setattr(tokenizer, "_is_inkling_tokenizer_cached", result)
    except Exception:
        pass
    return result


def resolve_chat_template_path(
    tokenizer: Any = None,
    cfg: dict[str, Any] | None = None,
    model_path: str | Path | None = None,
) -> Path | None:
    """Resolve an explicit ``cfg['chat_template']`` or built-in override, else ``None`` (native)."""
    root = _code_root()
    explicit = (cfg or {}).get("chat_template")
    if explicit:
        p = Path(str(explicit)).expanduser()
        if not p.is_absolute():
            p = root / p
        if not p.is_file():
            raise FileNotFoundError(f"Configured chat_template not found: {p}")
        return p

    mpath = model_path or (cfg or {}).get("path") or getattr(tokenizer, "name_or_path", None)
    mtype = _model_type(mpath)
    if mtype in BUILTIN_CHAT_TEMPLATES:
        return root / BUILTIN_CHAT_TEMPLATES[mtype]

    # Fallback when tokenizer is loaded from a hub cache without a local config.json path.
    if tokenizer is not None and is_inkling_tokenizer(tokenizer):
        return root / BUILTIN_CHAT_TEMPLATES["inkling_mm_model"]
    return None


def configure_tokenizer(tokenizer: Any, cfg: dict[str, Any] | None = None) -> Any:
    """Apply any configured or built-in chat template and token defaults to ``tokenizer``."""
    template_path = resolve_chat_template_path(tokenizer=tokenizer, cfg=cfg)
    if template_path is not None:
        tokenizer.chat_template = template_path.read_text()

    if cfg and cfg.get("eos_token"):
        tokenizer.eos_token = cfg["eos_token"]
    elif is_inkling_tokenizer(tokenizer):
        tokenizer.eos_token = "<|content_model_end_sampling|>"

    if getattr(tokenizer, "pad_token_id", None) is None:
        if cfg and cfg.get("pad_token"):
            tokenizer.pad_token = cfg["pad_token"]
        elif is_inkling_tokenizer(tokenizer):
            tokenizer.pad_token = "<|endoftext|>"
    return tokenizer


def chat_template_kwargs_for(
    tokenizer: Any,
    kwargs: dict[str, Any] | None = None,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return chat-template kwargs using one consistent template for both thinking-off and thinking-on."""
    result = dict(kwargs or {})
    configure_tokenizer(tokenizer, cfg=cfg)
    template_path = resolve_chat_template_path(tokenizer=tokenizer, cfg=cfg)
    if template_path is not None:
        result["chat_template"] = tokenizer.chat_template

    if is_inkling_tokenizer(tokenizer):
        thinking_on = result.get("enable_thinking") is True or (
            result.get("reasoning_effort") not in (None, "none", 0, 0.0)
            and result.get("enable_thinking") is not False
        )
        if not thinking_on:
            result.setdefault("enable_thinking", False)
            result["reasoning_effort"] = "none"
    return result


def thinking_off_chat_kwargs(tokenizer: Any, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Explicit thinking-off kwargs for evaluators with fixed no-thinking prompts."""
    return chat_template_kwargs_for(tokenizer, {"enable_thinking": False}, cfg=cfg)


def generation_tokenizer(
    model_path: str | Path,
    engine_tokenizer: Any,
    cfg: dict[str, Any] | None = None,
) -> Any:
    """Load a standalone HF tokenizer for prompt rendering when a template override applies."""
    template_path = resolve_chat_template_path(
        tokenizer=engine_tokenizer, cfg=cfg, model_path=model_path
    )
    if template_path is None:
        return engine_tokenizer
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if is_inkling_tokenizer(engine_tokenizer):
        vocab = engine_tokenizer.get_vocab()
        if any(tokenizer.convert_tokens_to_ids(t) != vocab[t] for t in INKLING_REQUIRED_TOKENS):
            raise ValueError("Inkling render tokenizer differs from engine tokenizer")
    return configure_tokenizer(tokenizer, cfg=cfg)


def strip_reasoning_channel(
    raw_text: str,
    *,
    delimiters: tuple[tuple[str, str], ...] = DEFAULT_REASONING_DELIMITERS,
) -> tuple[str, bool]:
    """Strip a leading reasoning block (e.g. ``<think>...</think>`` or ``<|content_thought|>...<|content_text|>``).

    Returns ``(final_text, had_reasoning)``. When no opening reasoning tag is present, returns
    ``(raw_text, False)`` unchanged.
    """
    for start, end in delimiters:
        if start in raw_text:
            if end in raw_text:
                after = raw_text.rsplit(end, 1)[1]
                return after.lstrip("\n"), True
            return "", True
    return raw_text, False
