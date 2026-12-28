"""Resolve tensor-parallel size (`$VLLM_TENSOR_PARALLEL_SIZE -> visible GPUs -> 1`) for local vLLM runs."""

import os


def visible_gpu_count() -> int:
    """Return the number of visible GPUs."""
    cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cuda_visible is not None and cuda_visible.strip():
        return len([d for d in cuda_visible.split(",") if d.strip()])
    try:
        # imported here, not at module scope: this module is pulled in by submit-side code that
        # must not pay for torch (and on a login node may not have a working CUDA build at all).
        import torch

        return torch.cuda.device_count() or 1
    except ImportError:
        return 1


def effective_tp() -> int:
    """Tensor-parallel size for this process."""
    env = os.environ.get("VLLM_TENSOR_PARALLEL_SIZE", "").strip()
    if env:
        try:
            n = int(env)
            if n > 0:
                return n
        except ValueError:
            pass
        # a malformed value is a typo in a submit script, not an instruction to serve on one card
        raise ValueError(
            f"VLLM_TENSOR_PARALLEL_SIZE must be a positive integer, got {env!r}"
        )
    return visible_gpu_count()
