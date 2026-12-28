"""Architecture-aware decoder discovery and explicit multi-GPU placement."""

from __future__ import annotations

import os
import torch


def decoder(model: torch.nn.Module) -> torch.nn.Module:
    queue = [model]
    seen = set()
    while queue:
        current = queue.pop(0)
        if id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(getattr(current, "layers", None), torch.nn.ModuleList) and len(current.layers) > 0:
            return current
        for attr in ("model", "language_model", "base_model", "backbone"):
            nxt = getattr(current, attr, None)
            if nxt is not None:
                queue.append(nxt)
    raise ValueError(f"Cannot locate native text decoder blocks on {type(model).__name__}")


def placement(model_type: str | None) -> dict:
    if model_type not in ("inkling_mm_model", "qwen4_exp", "qwen4_moe"):
        return {}
    default_cap = "240"
    if model_type in ("qwen4_exp", "qwen4_moe") and torch.cuda.is_available():
        total_gib = int(torch.cuda.get_device_properties(0).total_memory // (1024**3))
        default_cap = str(max(1, total_gib - 8))
    cap = int(os.environ.get("TRAIN_MAX_MEMORY_GIB", default_cap))
    if cap <= 0:
        raise ValueError("Invalid GPU memory cap")
    return {"max_memory": {**{i: f"{cap}GiB" for i in range(torch.cuda.device_count())}, "cpu": "0GiB"}}


def lens_coordinates(hidden: torch.Tensor, config) -> torch.Tensor:
    """Collapse multi-stream HyperConnection block outputs (`[B, S, hc_count * d]`) to stream mean (`[B, S, d]`)."""
    text = getattr(config, "text_config", config)
    streams = int(getattr(text, "hc_count", 1) or 1)
    width = int(text.hidden_size)
    if streams <= 1 or hidden.shape[-1] != streams * width:
        return hidden
    return hidden.unflatten(-1, (streams, width)).mean(-2)
