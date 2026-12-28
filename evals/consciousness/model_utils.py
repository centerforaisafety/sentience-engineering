"""PEFT adapter attachment safeguards for Transformers 5.x and MoE checkpoints."""

from __future__ import annotations

import contextlib
import warnings

_PEFT_PATCHED = False


def patch_peft_conversion(no_convert: bool = False) -> None:
    """Bypass PEFT checkpoint-conversion mapping when the adapter does not touch routed experts."""
    global _PEFT_PATCHED
    if _PEFT_PATCHED:
        return
    try:
        import peft.utils.transformers_weight_conversion as _twc
    except ModuleNotFoundError:
        return
    _orig = _twc.convert_peft_adapter_state_dict_for_transformers
    _orig_cfg = _twc.convert_peft_config_for_transformers

    def _safe(model, peft_config, adapter_state_dict, adapter_name="default"):
        if no_convert or not any(".experts." in k for k in adapter_state_dict):
            return adapter_state_dict
        return _orig(model, peft_config, adapter_state_dict, adapter_name=adapter_name)

    def _safe_cfg(peft_config, model, conversions):
        if no_convert or not any(".experts." in t for t in (peft_config.target_modules or [])):
            return None
        return _orig_cfg(peft_config, model, conversions)

    _twc.convert_peft_adapter_state_dict_for_transformers = _safe
    _twc.convert_peft_config_for_transformers = _safe_cfg
    _PEFT_PATCHED = True


@contextlib.contextmanager
def strict_adapter_load():
    """Raise if PEFT warns about missing adapter keys instead of silently running the base model."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        yield
    for item in caught:
        msg = str(item.message)
        if "missing adapter keys" in msg.lower():
            raise RuntimeError(
                "LoRA adapter failed to attach (PEFT missing adapter keys): "
                + msg[msg.find("[") :][:300]
            )
        warnings.warn_explicit(item.message, item.category, item.filename, item.lineno)
