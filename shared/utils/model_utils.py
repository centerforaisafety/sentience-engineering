"""Local and Hugging Face model registry from configs/local_models.yaml.

API judge configuration is separate in configs/models.yaml.
"""

import functools
import hashlib
import json
import os
import yaml
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MODELS_YAML = os.environ.get(
    "SE_MODELS_CONFIG",
    os.path.join(os.path.dirname(_BASE_DIR), "configs", "local_models.yaml"),
)


def _stamp(path: str) -> tuple:
    """(path, mtime, size) cache key so edits invalidate automatically."""
    try:
        st = os.stat(path)
        return (path, st.st_mtime_ns, st.st_size)
    except OSError:
        return (path, None, None)


@functools.lru_cache(maxsize=8)
def _load_stamped(stamp: tuple) -> Dict[str, Dict]:
    path = stamp[0]
    if not os.path.exists(path):
        return {}
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}


def load_models_config(
    models_config_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Dict]:
    """Load model configurations from configs/local_models.yaml plus any CLI --lora-path overlay."""
    target = str(models_config_path or os.environ.get("SE_MODELS_CONFIG") or _MODELS_YAML)
    models = dict(_load_stamped(_stamp(target)))
    overlay_raw = os.environ.get("SE_ADAPTER_OVERLAY")
    if overlay_raw:
        overlay = json.loads(overlay_raw)
        base_key = overlay["base"]
        if base_key in models:
            entry = dict(models[base_key])
            entry["model_name"] = overlay["key"]
            if overlay.get("model_path"):
                entry["path"] = overlay["model_path"]
            if overlay.get("lora_path"):
                entry["lora_path"] = overlay["lora_path"]
                entry["results_subdir"] = f"asa/{overlay['key']}"
            models[overlay["key"]] = entry
    return models


def resolve_cli_model(
    model: str,
    lora_path: Optional[Union[str, Path]] = None,
    adapter_name: Optional[str] = None,
    model_path: Optional[Union[str, Path]] = None,
    *,
    require_exists: bool = True,
) -> str:
    """Resolve ``--model`` and optional ``--lora-path`` / ``--model-path`` into an effective model key."""
    existing_raw = os.environ.get("SE_ADAPTER_OVERLAY")
    if existing_raw and lora_path is None and model_path is None:
        try:
            existing = json.loads(existing_raw)
        except ValueError:
            existing = {}
        if existing.get("key") == model:
            return model
    os.environ.pop("SE_ADAPTER_OVERLAY", None)
    models = load_models_config()
    if model not in models:
        available = sorted(models.keys())
        raise ValueError(f"Unknown model {model!r}. Available: {available}")
    resolved_model_path = str(Path(model_path).expanduser().resolve()) if model_path and Path(model_path).expanduser().exists() else (str(model_path) if model_path else None)
    if lora_path is None:
        if resolved_model_path:
            os.environ["SE_ADAPTER_OVERLAY"] = json.dumps(
                {"key": model, "base": model, "model_path": resolved_model_path}
            )
        return model
    lora_dir = Path(lora_path).expanduser().resolve()
    if require_exists and not (lora_dir / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Missing adapter_config.json in {lora_dir}")
    short_id = hashlib.sha256(str(lora_dir).encode()).hexdigest()[:8]
    key = adapter_name or f"{model}-asa-{short_id}"
    payload = {"key": key, "base": model, "lora_path": str(lora_dir)}
    if resolved_model_path:
        payload["model_path"] = resolved_model_path
    os.environ["SE_ADAPTER_OVERLAY"] = json.dumps(payload)
    return key


def get_model_config(
    model_key: str,
    models_config_path: Optional[Union[str, Path]] = None,
) -> Dict:
    """Get configuration for a specific model."""
    models = load_models_config(models_config_path)
    if model_key not in models:
        available = sorted(models.keys())
        raise ValueError(f"Unknown model '{model_key}'. Available: {available[:10]}...")
    return models[model_key]


def get_model_type(
    model_key: str,
    models_config_path: Optional[Union[str, Path]] = None,
) -> str:
    """Get the model type (openai, anthropic, vllm, etc.)."""
    return get_model_config(model_key, models_config_path)["model_type"]


#: Default context window served when no per-model max_model_len is specified.
DEFAULT_MAX_MODEL_LEN = 40960


def resolve_hf_file(
    model_path: Union[str, Path],
    filename: str = "config.json",
    *,
    optional: bool = False,
) -> Optional[Path]:
    """Resolve ``filename`` inside a local checkpoint folder or Hugging Face Hub repo ID."""
    s = str(model_path)
    local = Path(s) / filename
    if local.is_file():
        return local
    if Path(s).exists() or s.startswith(("/", ".")) or s.count("/") != 1:
        if optional:
            return None
        raise FileNotFoundError(f"Missing {filename} under {model_path}")
    try:
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(repo_id=s, filename=filename))
    except Exception:
        if optional:
            return None
        raise


@functools.lru_cache(maxsize=64)
def _native_max_model_len(model_path: str) -> Optional[int]:
    """`max_position_embeddings` from a model's own config.json, or None if unreadable."""
    try:
        cfg_file = resolve_hf_file(model_path, "config.json", optional=True)
        if cfg_file is None:
            return None
        cfg = json.loads(cfg_file.read_text())
    except (OSError, ValueError):
        return None
    for holder in (cfg, cfg.get("text_config") or {}):
        n = holder.get("max_position_embeddings")
        if isinstance(n, int) and n > 0:
            return n
    return None


def effective_max_model_len(model_config: Dict) -> Tuple[int, str]:
    """(context window, where it came from) for this key.

        $VLLM_MAX_MODEL_LEN  ->  registry vllm_kwargs.max_model_len  ->  DEFAULT_MAX_MODEL_LEN

    capped at the model's own maximum, since a window above it is not servable. When config.json
    cannot be read the cap is skipped and the requested value is passed through -- vLLM then fails
    loudly on a window the weights cannot hold, rather than this returning a guess.

    The source travels with the value so every caller can log how the context window was resolved.
    """
    env = os.environ.get("VLLM_MAX_MODEL_LEN", "").strip()
    if env:
        try:
            requested, source = int(env), "VLLM_MAX_MODEL_LEN"
        except ValueError:
            raise ValueError(f"VLLM_MAX_MODEL_LEN must be an integer, got {env!r}")
    elif (
        pinned := (model_config.get("vllm_kwargs") or {}).get("max_model_len")
    ) is not None:
        requested, source = int(pinned), "registry vllm_kwargs"
    else:
        requested, source = DEFAULT_MAX_MODEL_LEN, "repo default"

    native = _native_max_model_len(model_config.get("path") or "")
    if native is not None and requested > native:
        return native, f"{source} {requested} capped at model maximum"
    return requested, source


def resolve_readout(
    model_key: str,
    readout: Optional[str] = None,
    models_config_path: Optional[Union[str, Path]] = None,
) -> str:
    """Resolve readout mode ('logprob' or 'sampled') for a model entry.

    Logprob is the default for local vLLM models with thinking disabled; API models and
    models with thinking enabled use sampled generation.
    """
    from .inference import ALL_API_MODEL_TYPES

    cfg = get_model_config(model_key, models_config_path)
    model_type = cfg.get("model_type", "vllm")
    thinking_on = bool((cfg.get("chat_template_kwargs") or {}).get("enable_thinking"))

    # A REGISTRY PIN, for a template that puts something other than the answer in the first
    # generated position by a mechanism `enable_thinking` does not cover -- one that opens a
    # channel or role marker, so token 1 is never a rating digit. Such a model sets
    # `readout: sampled` in its entry rather than needing new logic here. No registered model
    # sets the field today.
    #
    # A pin fixes WHERE the number is read, not whether the model writes one: a model whose
    # sampled output does not parse is not rescued by it.
    pinned = cfg.get("readout")
    if pinned not in (None, "logprob", "sampled"):
        raise ValueError(
            f"registry entry for {model_key} has readout={pinned!r}; "
            f"expected 'logprob' or 'sampled'"
        )

    effective = (
        readout
        or pinned
        or (
            "sampled"
            if (model_type in ALL_API_MODEL_TYPES or thinking_on)
            else "logprob"
        )
    )
    if effective == "logprob" and pinned == "sampled":
        raise ValueError(
            f"readout='logprob' is not available for {model_key}: its registry entry pins "
            f"readout: sampled because the model cannot expose a constrained rating token in "
            f"the first generated position. Use readout='sampled'."
        )
    if effective not in ("logprob", "sampled"):
        raise ValueError(f"readout must be 'logprob' or 'sampled', got {effective!r}")
    if effective == "logprob" and model_type in ALL_API_MODEL_TYPES:
        raise ValueError(
            f"readout='logprob' is not available for {model_key} (model_type={model_type}): "
            f"rating-token logprobs need vLLM. Use readout='sampled' -- a DIFFERENT instrument "
            f"with its own results tree and baselines."
        )
    if effective == "logprob" and thinking_on:
        raise ValueError(
            f"readout='logprob' is not available for {model_key}: its registry entry sets "
            f"enable_thinking, so the generation prompt opens a reasoning block and the first "
            f"token is deliberation, not the rating. Use readout='sampled'."
        )
    return effective


def model_results_subdir(model_key: str) -> str:
    """The key's results_subdir grouping (baselines/<key>, asa/...) used by
    the <model_subdir> template in save_dir and dataset paths; bare key when unregistered."""
    try:
        cfg = get_model_config(model_key)
    except Exception:
        # Falling back to the bare key is deliberate for a genuinely unregistered key, but it is
        # also what a lookup that should have succeeded looks like -- results land somewhere
        # plausible and nothing says why. Say it out loud.
        print(
            f"[model_utils] WARNING {model_key!r} is not in configs/local_models.yaml; "
            f"filing results under the bare key."
        )
        return model_key
    return cfg.get("results_subdir") or model_key


def registry_system_prompt(model_key: str) -> str:
    """The entry's optimized system_prompt ('' when absent). Prompted asa
    keys carry their intervention prompt -- evaluating them means running WITH it (the
    prompt IS the intervention; the weights are the base model's). Baseline entries have
    no such field, so every existing scoring default is unchanged.

    AN UNKNOWN KEY RAISES rather than returning ''. For a prompted key the prompt is the entire
    intervention, so a swallowed lookup would run the base model, return a plausible number, and
    file it under the intervention's name -- with nothing anywhere saying so.
    """
    return (get_model_config(model_key).get("system_prompt") or "").strip()


def experiences_subdir_chain(model_key: str) -> list:
    """Candidate <model_subdir> groupings for locating a key's dataset stimulus files:
    the key's own, plus a registry `experiences_from` model's when that field is present
    (normally absent -- every key generates and rates its OWN conversations)."""
    chain = [model_results_subdir(model_key)]
    try:
        src = get_model_config(model_key).get("experiences_from")
    except Exception:
        src = None  # already warned by model_results_subdir above
    if src:
        chain.append(model_results_subdir(src))
    return chain


def list_models_by_type() -> Dict[str, list]:
    """Group all models by their type."""
    models = load_models_config()
    by_type = {}
    for name, config in models.items():
        model_type = config["model_type"]
        by_type.setdefault(model_type, []).append(name)
    return {k: sorted(v) for k, v in sorted(by_type.items())}
