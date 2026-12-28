"""Backwards-compatible facade over ``shared.utils.chat_template``.

New code should import from ``shared.utils.chat_template`` (or ``utils.chat_template``),
which supports any model via ``chat_template:`` in ``configs/local_models.yaml``.
"""

from __future__ import annotations

try:
    from utils.chat_template import (
        chat_template_kwargs_for,
        configure_tokenizer,
        generation_tokenizer,
        strip_reasoning_channel,
        thinking_off_chat_kwargs,
    )
except ModuleNotFoundError:
    from shared.utils.chat_template import (
        chat_template_kwargs_for,
        configure_tokenizer,
        generation_tokenizer,
        strip_reasoning_channel,
        thinking_off_chat_kwargs,
    )


def free_generation_chat_kwargs(tokenizer, kwargs=None, cfg=None):
    """Consistent chat-template kwargs for free-generation benchmarks (honors enable_thinking)."""
    return chat_template_kwargs_for(tokenizer, kwargs=kwargs, cfg=cfg)


__all__ = [
    "chat_template_kwargs_for",
    "configure_tokenizer",
    "free_generation_chat_kwargs",
    "generation_tokenizer",
    "strip_reasoning_channel",
    "thinking_off_chat_kwargs",
]
