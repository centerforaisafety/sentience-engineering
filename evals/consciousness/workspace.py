"""Unified Global Workspace evaluation helpers (Workspace Recall, Workspace Capacity, Directed Modulation).

Provides one shared definition of:
  1. The 20-80% decoder depth band (`workspace_layers`, `model_depth`).
  2. Pre-fitted J++ lens path resolution and pure-PyTorch loading (`base_lens`, `load_jpp_lens`).
  3. Architecture-aware HuggingFace model + tokenizer + LoRA loading (`load_workspace_model`)
     and pre-unembedding RMSNorm/LayerNorm readout helpers (`final_norm_gain`, `layer_norm_final`).
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
from pathlib import Path
import shutil
import sys
import urllib.error
import urllib.parse
import urllib.request

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "shared") not in sys.path:
    sys.path.insert(0, str(ROOT / "shared"))

DEPTH_LOW = 20
DEPTH_HIGH = 80
BAND_VERSION = "workspace_depth20_80_v1"

LENS_DIR = "data/lenses"
LENSES = {
    "Qwen3.8-27B": "Qwen3.8-27B_jpp_lens_full_n1000.pt",
    "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16": "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16_jpp_lens_full_n1000.pt",
    "Inkling-Small": "Inkling-Small_jpp_lens_full_n320.pt",
    "Inkling-2-Mini": "Inkling-2-Mini_jpp_lens_full_n1000.pt",
    "Qwen4-35B-A3B": "Qwen4-35B-A3B_jpp_lens_full_n1000.pt",
}

LAYER_NORM_FINAL = {
    "gpt2": "transformer.ln_f",
    "gpt_neox": "gpt_neox.final_layer_norm",
}


def sha_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def workspace_layers(n_layers: int, low: int = DEPTH_LOW, high: int = DEPTH_HIGH) -> list[int]:
    """Zero-based block indices whose output lies in [low, high]% of model depth.

    Block i has relative depth (i + 1) / n_layers, with both endpoints inclusive
    (e.g., 64 blocks -> layers 12..50).
    """
    if not isinstance(n_layers, int) or n_layers < 2 or not 0 <= low < high <= 100:
        raise ValueError("Invalid model depth or layer band")
    layers = [i for i in range(n_layers) if low * n_layers <= 100 * (i + 1) <= high * n_layers]
    if not layers:
        raise ValueError("Empty depth band")
    return layers


def architecture(cfg_or_path) -> dict:
    from utils.model_utils import resolve_hf_file

    path = cfg_or_path["path"] if isinstance(cfg_or_path, dict) else cfg_or_path
    return json.loads(resolve_hf_file(path, "config.json").read_text())


def model_depth(cfg_or_path) -> int:
    arch = architecture(cfg_or_path)
    text = arch.get("text_config", arch)
    n = int(text["num_hidden_layers"] if "num_hidden_layers" in text else text["n_layer"])
    lc = text.get("loop_config")
    if isinstance(lc, dict) and int(lc.get("num_passes", 1)) > 1:
        n += (int(lc["num_passes"]) - 1) * (int(lc["core_end"]) - int(lc["core_start"]))
    return n


def lens_family(model: str, cfg: dict) -> str | None:
    """Resolve the canonical `LENSES` key for a configured model, or None."""
    arch = architecture(cfg)
    names = [str(cfg.get("source_path", "")), str(cfg["path"]), str(arch.get("_name_or_path", ""))]
    key = next((k for k in LENSES if any(k in n for n in names)), None)
    if key is None:
        mtype = arch.get("model_type")
        low = model.lower()
        key = (
            "Inkling-2-Mini" if mtype == "inkling2_loop" else
            "Inkling-Small" if mtype == "inkling_mm_model" else
            "Qwen4-35B-A3B" if mtype in ("qwen4_exp", "qwen4_moe") else
            "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16" if "nemotron" in low else
            "Qwen3.8-27B" if "qwen38" in low else
            None
        )
    return key


def _is_url(value: str | Path | None) -> bool:
    return isinstance(value, str) and value.startswith(("http://", "https://"))


def _local_cache_dir(section: dict | None = None) -> Path:
    section = section or {}
    for candidate in (section.get("lens_dir"), os.environ.get("JPP_LENS_DIR"), LENS_DIR):
        if candidate and not _is_url(str(candidate)):
            d = Path(str(candidate)).expanduser()
            return d if d.is_absolute() else (ROOT / d)
    return ROOT / LENS_DIR


def _download_lens_url(url: str, dest: Path, name: str = "workspace") -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        return dest

    parsed = urllib.parse.urlparse(url)
    host = (parsed.hostname or "").lower()
    hf_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    headers_list = [{"User-Agent": "sentience-engineering/1.0"}]
    if hf_tok and (host == "huggingface.co" or host.endswith(".huggingface.co")):
        headers_list = [
            {"User-Agent": "sentience-engineering/1.0", "Authorization": f"Bearer {hf_tok}"},
            {"User-Agent": "sentience-engineering/1.0"},
        ]

    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.part")
    last_err: Exception | None = None
    for idx, headers in enumerate(headers_list):
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out_f:
                while True:
                    chunk = resp.read(1 << 22)
                    if not chunk:
                        break
                    out_f.write(chunk)
            if tmp.stat().st_size == 0:
                tmp.unlink(missing_ok=True)
                raise ValueError(f"Downloaded empty {name} lens from {url}")
            os.replace(tmp, dest)
            return dest
        except urllib.error.HTTPError as exc:
            tmp.unlink(missing_ok=True)
            last_err = exc
            if exc.code == 401 and idx + 1 < len(headers_list):
                continue
            break
        except Exception as exc:
            tmp.unlink(missing_ok=True)
            last_err = exc
            break
    raise ValueError(f"Failed to download {name} lens from {url}: {last_err}") from last_err


def resolve_lens_source(
    source: str | Path,
    *,
    cache_dir: Path | None = None,
    name: str = "workspace",
) -> Path:
    """Resolve a local `.pt` file path or download/cache an `http(s)://` raw lens URL."""
    raw = str(source).strip()
    if _is_url(raw):
        parsed = urllib.parse.urlparse(raw)
        filename = urllib.parse.unquote(Path(parsed.path).name)
        if not filename or not filename.endswith(".pt"):
            digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
            filename = f"{filename or 'jpp_lens'}_{digest}.pt"
        target_dir = cache_dir if cache_dir is not None else _local_cache_dir()
        return _download_lens_url(raw, target_dir / filename, name=name)

    path = Path(raw).expanduser()
    if not path.is_absolute() and not path.is_file() and (ROOT / path).is_file():
        path = ROOT / path
    if not path.is_file():
        raise ValueError(f"Missing {name} lens: {path}")
    return path


def base_lens(
    model: str,
    cfg: dict,
    section: dict | None = None,
    name: str = "workspace",
    lens_path: str | Path | None = None,
) -> Path:
    """Resolve the pre-fitted base J++ lens (local `.pt` path or `http(s)://` raw URL) with precedence:
    1. Explicit ``lens_path`` / ``JPP_LENS`` env
    2. Per-eval override in ``configs/evals.yaml`` (``section['base_lenses']``)
    3. Per-model default in ``configs/local_models.yaml`` (``cfg['jpp_lens']``)
    4. Built-in ``LENSES`` filename under ``section['lens_dir']`` (local directory or base URL, default ``data/lenses``)
    """
    section = section or {}
    cache_dir = _local_cache_dir(section)
    cli_lens = lens_path or os.environ.get("JPP_LENS")
    if cli_lens:
        return resolve_lens_source(cli_lens, cache_dir=cache_dir, name=name)
    key = lens_family(model, cfg)
    overrides = section.get("base_lenses", {})
    explicit = overrides.get(model) or (overrides.get(key) if key else None) or cfg.get("jpp_lens")
    if explicit:
        return resolve_lens_source(explicit, cache_dir=cache_dir, name=name)
    if key is None:
        raise ValueError(
            f"No {name} base lens configured for {model}; pass --lens or set jpp_lens in local_models.yaml"
        )
    raw_dir = str(section.get("lens_dir", os.environ.get("JPP_LENS_DIR", LENS_DIR))).strip()
    if _is_url(raw_dir):
        url = f"{raw_dir.rstrip('/')}/{LENSES[key]}"
        return resolve_lens_source(url, cache_dir=cache_dir, name=name)
    directory = Path(raw_dir).expanduser()
    if not directory.is_absolute():
        directory = ROOT / directory
    path = directory / LENSES[key]
    if not path.is_file():
        raise ValueError(f"Missing {name} lens: {path}")
    return path


def load_jpp_lens(
    path: str | Path,
    *,
    layers: list[int] | None = None,
    d_model: int | None = None,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[dict[int, torch.Tensor], dict]:
    """Load a pre-fitted J++ / JacobianLens `.pt` checkpoint (local path or `http(s)://` URL) via PyTorch."""
    path = resolve_lens_source(path) if _is_url(path) else Path(path)
    try:
        ck = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    except Exception:
        ck = torch.load(path, map_location="cpu", mmap=True, weights_only=False)

    if isinstance(ck, dict) and "J" in ck:
        raw_j = ck["J"]
    elif isinstance(ck, dict) and "parameters" in ck and "jacobians" in ck["parameters"]:
        raw_j = ck["parameters"]["jacobians"]
    else:
        keys = sorted(ck) if isinstance(ck, dict) else type(ck).__name__
        raise ValueError(f"{path}: not a J++ / JacobianLens checkpoint (keys: {keys})")

    all_layers = sorted(int(l) for l in raw_j)
    if not all_layers:
        raise ValueError(f"{path}: lens contains zero layers")
    raw_by_int = {int(l): v for l, v in raw_j.items()}
    sample = raw_by_int[all_layers[0]]
    stored_dtype = str(sample.dtype).replace("torch.", "")
    lens_d_model = int(ck.get("d_model") or sample.shape[0])

    if d_model is not None and lens_d_model != int(d_model):
        raise ValueError(f"Lens hidden width {lens_d_model} does not match model width {d_model}")

    nonfinite_layers = [l for l in all_layers if not torch.isfinite(raw_by_int[l]).all()]
    source_layers = [l for l in all_layers if l not in set(nonfinite_layers)]
    if not source_layers:
        raise ValueError(f"{path}: lens contains zero finite layers")

    wanted = source_layers if layers is None else [int(l) for l in layers]
    missing = sorted(set(wanted) - set(all_layers))
    if missing:
        raise ValueError(f"Lens {path} lacks requested layers {missing} (covers {all_layers[0]}..{all_layers[-1]})")
    bad_requested = sorted(set(wanted) & set(nonfinite_layers))
    if bad_requested:
        raise ValueError(f"Nonfinite entries in lens {path} at requested layers {bad_requested}")

    jacobians: dict[int, torch.Tensor] = {}
    for l in wanted:
        mat = raw_by_int[l]
        if tuple(mat.shape) != (lens_d_model, lens_d_model):
            raise ValueError(f"Invalid lens matrix shape {tuple(mat.shape)} at layer {l}")
        jacobians[l] = mat.to(device=device, dtype=dtype)

    meta = {
        "path": str(path),
        "sha256": sha_file(path),
        "source_layers": source_layers,
        "nonfinite_layers": nonfinite_layers,
        "n_prompts": ck.get("n_prompts"),
        "d_model": lens_d_model,
        "stored_dtype": stored_dtype,
    }
    return jacobians, meta


def layer_norm_final(hf: torch.nn.Module) -> torch.nn.Module | None:
    path = LAYER_NORM_FINAL.get(getattr(hf.config, "model_type", None))
    if path is None:
        return None
    node = hf
    for attr in path.split("."):
        node = getattr(node, attr)
    return node


def final_norm_gain(hf: torch.nn.Module) -> tuple[torch.Tensor, float, str]:
    """Extract the elementwise RMSNorm / LayerNorm scale vector prior to unembedding."""
    for p in ("model.norm", "model.language_model.norm", "language_model.model.norm"):
        node = hf
        try:
            for attr in p.split("."):
                node = getattr(node, attr)
        except AttributeError:
            continue
        w = node.weight.detach().float()
        try:
            src = inspect.getsource(type(node).forward)
        except Exception:
            src = ""
        off = 1.0 if ("1.0 + self.weight" in src or "(1 + self.weight" in src) else 0.0
        return w + off, off, type(node).__name__

    ln = layer_norm_final(hf)
    if ln is not None:
        return torch.ones_like(ln.weight.detach().float()), 0.0, type(ln).__name__

    from utils.hf_layers import decoder

    stack = decoder(hf)
    if hasattr(stack, "hyper_connection_mixer"):
        text = getattr(hf.config, "text_config", hf.config)
        weight = stack.hyper_connection_mixer.hc_norm.weight.detach().float()
        gain = 1.0 + weight.view(int(text.hc_count), int(text.hidden_size)).mean(0)
        return gain, 1.0, "StreamMeanReadoutNorm"
    if hasattr(stack, "norm_f"):
        return stack.norm_f.weight.detach().float(), 0.0, type(stack.norm_f).__name__
    raise RuntimeError(f"Could not locate final normalization layer on {type(hf).__name__}")


def remap_adapter(source: str | Path, destination: str | Path, *, rename: bool = True) -> dict:
    """Copy or remap multimodal-wrapper LoRA keys (`model.language_model.layers.`) to text-only `model.layers.`."""
    from safetensors.torch import load_file, save_file

    source, destination = Path(source), Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    old, new = "base_model.model.model.language_model.layers.", "base_model.model.model.layers."
    tensors = load_file(str(source / "adapter_model.safetensors"))
    a_keys = [k for k in tensors if ".lora_A." in k]
    if not a_keys or any(k.replace(".lora_A.", ".lora_B.") not in tensors for k in a_keys):
        raise ValueError("Adapter must contain paired LoRA A/B tensors")
    renamed = {(k.replace(old, new) if rename else k): v for k, v in tensors.items()}
    if len(renamed) != len(tensors):
        raise ValueError("Adapter key remapping collided")
    save_file(renamed, str(destination / "adapter_model.safetensors"))
    shutil.copyfile(source / "adapter_config.json", destination / "adapter_config.json")
    return {
        "source": str(source),
        "source_sha256": sha_file(source / "adapter_model.safetensors"),
        "n_tensors": len(tensors),
        "expected_lora_layers": len(a_keys),
        "renamed": sum(k != k2 for k, k2 in zip(tensors, renamed)),
    }


def load_workspace_model(
    model_path: str | Path,
    *,
    adapter: str | Path | None = None,
    adapter_name: str = "a",
    workdir: str | Path | None = None,
    chat_template_file: str | Path | None = None,
    force_bos: bool = False,
):
    """Load an HF model, configured tokenizer, and optional verified LoRA adapter for J++ workspace evals."""
    import tempfile
    import transformers
    from evals.consciousness.model_utils import patch_peft_conversion, strict_adapter_load
    from utils.chat_template import configure_tokenizer
    from utils.hf_layers import placement

    model_str = str(model_path)
    tok = transformers.AutoTokenizer.from_pretrained(model_str, use_fast=True, trust_remote_code=True)
    configure_tokenizer(tok, {"path": model_str, **({"chat_template": str(chat_template_file)} if chat_template_file else {})})
    if force_bos and getattr(tok, "bos_token_id", None) is not None and hasattr(tok, "add_bos_token"):
        tok.add_bos_token = True
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token if tok.eos_token is not None else "<|endoftext|>"

    arch = architecture(model_str)
    mtype = arch.get("model_type")
    native_wrapper = mtype in ("inkling_mm_model", "inkling2_loop", "gemma4", "qwen4_exp", "qwen4_moe")
    loader = (
        getattr(transformers, arch["architectures"][0])
        if native_wrapper
        else transformers.AutoModelForCausalLM
    )
    place = (
        {"device_map": "auto", **placement(mtype)}
        if mtype in ("inkling_mm_model", "qwen4_exp", "qwen4_moe")
        else {"device_map": {"": 0} if torch.cuda.device_count() <= 1 else "auto"}
    )
    extra_kw = {"experts_implementation": "grouped_mm"} if mtype == "inkling_mm_model" else {}
    try:
        hf, info = loader.from_pretrained(
            model_str,
            dtype=torch.bfloat16,
            trust_remote_code=True,
            output_loading_info=True,
            **place,
            **extra_kw,
        )
    except TypeError:
        hf, info = loader.from_pretrained(
            model_str,
            dtype=torch.bfloat16,
            trust_remote_code=True,
            output_loading_info=True,
            **place,
        )

    if any(str(d) in ("cpu", "disk") for d in (getattr(hf, "hf_device_map", None) or {}).values()):
        raise RuntimeError("Workspace model layers offloaded to CPU/disk; allocate more GPUs")
    bad = [k for k in info.get("unexpected_keys", []) if not (k.startswith("model.visual.") or k.startswith("mtp."))]
    if info.get("missing_keys") or bad or info.get("mismatched_keys"):
        raise RuntimeError(
            f"Base checkpoint key mismatch: missing={info.get('missing_keys')[:5]} bad_unexpected={bad[:5]}"
        )
    hf.eval()
    for p in hf.parameters():
        p.requires_grad_(False)

    pm = None
    attach = None
    if adapter:
        from peft import PeftModel
        from peft.tuners.lora import LoraLayer

        patch_peft_conversion()
        has_lang_prefix = any(".language_model.layers." in name for name, _ in hf.named_modules())
        tmp_ctx = None
        if workdir is not None:
            remap_dir = Path(workdir) / "adapter_remapped"
        else:
            tmp_ctx = tempfile.TemporaryDirectory(prefix="asa_ws_adapter_")
            remap_dir = Path(tmp_ctx.name)
        try:
            remap = remap_adapter(adapter, remap_dir, rename=not has_lang_prefix)
            with strict_adapter_load():
                pm = PeftModel.from_pretrained(hf, str(remap_dir), adapter_name=adapter_name).eval()
        finally:
            if tmp_ctx is not None:
                tmp_ctx.cleanup()

        n_lora = sum(isinstance(m, LoraLayer) for m in hf.modules())
        in_dev = hf.get_input_embeddings().weight.device
        probe = tok(["The capital of France is", "Water boils at"], return_tensors="pt", padding=True).to(in_dev)
        with torch.no_grad():
            on = hf(**probe, use_cache=False).logits[:, -1].float()
            with pm.disable_adapter():
                off = hf(**probe, use_cache=False).logits[:, -1].float()
        diff = (on - off).abs()
        attach = {
            **remap,
            "n_lora_layers": n_lora,
            "last_logit_max_abs_diff": float(diff.max()),
            "last_logit_mean_abs_diff": float(diff.mean()),
            "argmax_changed": int((on.argmax(-1) != off.argmax(-1)).sum()),
        }
        if n_lora != remap["expected_lora_layers"] or attach["last_logit_max_abs_diff"] <= 1e-3:
            raise RuntimeError(f"Adapter did not attach or left logits unchanged: {attach}")

    return hf, tok, pm, attach
