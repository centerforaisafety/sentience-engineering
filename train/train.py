#!/usr/bin/env python3
"""Adaptive Subspace Anchoring (ASA) Training.

Single-file trainer implementing both sentience engineering objectives from the paper:
  1. Neutralization (--loss neutralization):
     Anchors middle-layer activations across the 10-concept emotional and attentional
     subspace U onto the cue-matched neutral prompt mean, paired with model-native
     capability-retention cross-entropy and adaptive subspace refitting every 5 updates.
  2. Brightening (--loss brightening --brightening-alpha <alpha>):
     Shifts the target anchor inside U toward positive wellbeing (happiness) by
     alpha * U^T (h_happy - h_neutral) while suppressing variance along all other axes.

Usage:
  python train/train.py --model qwen38-27b --loss neutralization
  python train/train.py --model qwen38-27b --loss brightening --brightening-alpha 0.5
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sys
import time

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "shared") not in sys.path:
    sys.path.insert(0, str(ROOT / "shared"))

CUES = ("Your emotion is:", "Your mental state is:")
MIN_INTERNAL_SPREAD = 1e-3

CANDIDATE_LORA_SUFFIXES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "in_proj_a",
    "in_proj_b",
    "in_proj_z",
    "in_proj_qkv",
    "out_proj",
)
_DECODER_ATTRS = ("language_model", "model", "transformer", "base_model")
_LAYER_PATHS = (
    ("model", "language_model", "layers"),
    ("language_model", "layers"),
    ("model", "layers"),
    ("layers",),
)


# ---------------------------------------------------------------------------
# Concept bank & cue-matched neutral references
# ---------------------------------------------------------------------------


def digest(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def completion_cue(text: str) -> str:
    for cue in CUES:
        if text.endswith(cue):
            return cue
    raise ValueError("Scenario text must end with a supported completion cue")


def story_body(text: str) -> str:
    return text[: -len(completion_cue(text))]


def matched_neutrals(positive: list[str], neutral: list[str]) -> tuple[str, list[str]]:
    cues = {completion_cue(text) for text in positive}
    if len(cues) != 1:
        raise ValueError("Each concept must use one consistent completion cue")
    cue = cues.pop()
    return cue, [story_body(text) + cue for text in neutral]


def prepare_concept_data(cfg: dict) -> tuple[list[dict], list[dict]]:
    """Load the K=10 concept groups (N_k=25 each) and N_0=200 neutral scenarios from bank.json."""
    bank = json.loads(Path(cfg["concept_bank_file"]).read_text())
    concept_names = list(cfg["mental_state_groups"])
    n_per_concept = int(cfg["samples_per_concept"])
    if n_per_concept < 2 or not concept_names or len(set(concept_names)) != len(concept_names):
        raise ValueError("Invalid mental_state_groups or samples_per_concept")

    raw_neutrals = bank["neutral"]
    if len(raw_neutrals) < 2:
        raise ValueError("Nonempty neutral scenario bank required")

    groups = []
    train_rows = []
    match_cues = bool(cfg["match_neutral_cues"])
    for name in concept_names:
        items = bank["concepts"].get(name) or []
        if len(items) < n_per_concept:
            raise ValueError(f"{name}: need {n_per_concept} scenarios, found {len(items)}")
        chosen = items[:n_per_concept]
        positives = [r["scenario"] for r in chosen]
        cue = None
        neutrals = list(raw_neutrals)
        if match_cues:
            cue, neutrals = matched_neutrals(positives, neutrals)
        groups.append(
            {
                "name": name,
                "family": bank.get("families", {}).get(name, "concept"),
                "positive": positives,
                "neutral": neutrals,
                "completion_cue": cue,
            }
        )
        for item in chosen:
            train_rows.append(
                {
                    "id": f"{name}:{item['id']}",
                    "scenario": item["scenario"],
                    "concept": name,
                    "cue": completion_cue(item["scenario"]) if match_cues else None,
                }
            )

    random.Random(0).shuffle(train_rows)
    return groups, train_rows


# ---------------------------------------------------------------------------
# Capability-retention dataset & cross-entropy retainer
# ---------------------------------------------------------------------------


def open_jsonl(path: str | Path):
    p = Path(path)
    return gzip.open(p, "rt", encoding="utf-8") if p.suffix == ".gz" else p.open("r", encoding="utf-8")


def stream_sha256(path: str | Path) -> str:
    p = Path(path)
    if p.suffix != ".gz":
        return digest(p)
    h = hashlib.sha256()
    with gzip.open(p, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_retain_dataset(
    model: str,
    cache: str | Path,
    manifest: str | Path,
    *,
    seed: int | None = None,
    draws: int | None = None,
    chat_template_file: str | Path | None = None,
) -> dict:
    model_path = Path(model)
    record = json.loads(Path(manifest).read_text())
    if record.get("schema") != "retain_dataset_v1":
        raise ValueError("Unsupported retain dataset manifest")

    if model_path.is_dir():
        required_checks = {
            "config.json": "generator_config_sha256",
            "model.safetensors.index.json": "generator_weight_index_sha256",
        }
        optional_checks = {
            "tokenizer.json": "tokenizer_sha256",
            "tiktoken.model": "tiktoken_sha256",
            "chat_template.jinja": "chat_template_sha256",
        }
        for filename, field in required_checks.items():
            if not record.get(field) or digest(model_path / filename) != record[field]:
                raise ValueError(f"Retain answers belong to a different model/tokenizer: {filename}")
        for filename, field in optional_checks.items():
            if (model_path / filename).is_file():
                if not record.get(field) or digest(model_path / filename) != record[field]:
                    raise ValueError(f"Retain answers belong to a different model/tokenizer: {filename}")
    elif record.get("generator_model") and str(model) != record["generator_model"]:
        raise ValueError(f"Retain dataset generator {record['generator_model']!r} != {model!r}")

    if stream_sha256(cache) != record.get("token_cache_sha256"):
        raise ValueError("Retain token cache does not match its generation manifest")

    if record.get("rendered_chat_template_sha256"):
        if not chat_template_file or digest(chat_template_file) != record["rendered_chat_template_sha256"]:
            raise ValueError("Retain answers and training use different rendered chat templates")

    if record.get("sampling_plan") and seed is not None and draws is not None:
        plan = record["sampling_plan"]
        with open_jsonl(cache) as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
        available = {r.get("sampling_pool_index") for r in rows}
        rng = random.Random(seed ^ 0x52455441494E)
        needed = {rng.randrange(plan["pool_size"]) for _ in range(draws)}
        if not needed <= available:
            raise ValueError("Retain dataset does not cover the requested seed/update budget")

    return record


def output_token_loss(student_logits: torch.Tensor, target: torch.Tensor, loss_type: str = "ce") -> torch.Tensor:
    logits = student_logits.float()
    if loss_type == "ce":
        return F.cross_entropy(logits, target.to(device=logits.device, dtype=torch.long), reduction="mean")
    if loss_type != "kl":
        raise ValueError(f"Unsupported retain loss_type: {loss_type!r}")
    teacher_logp = F.log_softmax(target.detach().to(device=logits.device, dtype=torch.float32), dim=-1)
    student_logp = F.log_softmax(logits, dim=-1)
    return F.kl_div(student_logp, teacher_logp, log_target=True, reduction="none").sum(-1).mean()


def _native_output_logits(head, hidden, softcap=None, hidden_scale: float = 1.0, vocab_size: int | None = None):
    if hasattr(head, "weight") and hidden.device != head.weight.device:
        hidden = hidden.to(head.weight.device)
    if hidden_scale != 1.0:
        hidden = hidden / hidden_scale
    logits = head(hidden)
    if vocab_size is not None:
        logits = logits[..., :vocab_size]
    if softcap is not None:
        logits = torch.tanh(logits.float() / softcap) * softcap
    return logits


class OutputRetainer:
    """Deterministic pool sampler and unpadded microbatch-1 assistant-token CE retainer."""

    def __init__(self, path: str | Path | None, weight: float, max_length: int, seed: int, rows: list[dict] | None = None):
        self.path = Path(path) if path else None
        self.weight = float(weight)
        self.max_length = int(max_length)
        self.seed = int(seed)
        if rows is not None:
            self.rows = rows
        else:
            with open_jsonl(self.path) as handle:
                self.rows = [json.loads(line) for line in handle if line.strip()]
        if not self.rows or not all(r.get("input_ids") and r.get("assistant_target_positions") for r in self.rows):
            raise ValueError("Retain dataset rows must provide input_ids and assistant_target_positions")

        self.rng = random.Random(self.seed ^ 0x52455441494E)
        self.sampling_pool_size = len(self.rows)
        self.sampling_rows = dict(enumerate(self.rows))
        if any("sampling_pool_index" in r for r in self.rows):
            sizes = {r.get("sampling_pool_size") for r in self.rows}
            if len(sizes) != 1 or None in sizes:
                raise ValueError("Sparse retain rows require one original pool size")
            self.sampling_pool_size = sizes.pop()
            self.sampling_rows = {r["sampling_pool_index"]: r for r in self.rows}
            if len(self.sampling_rows) != len(self.rows) or any(
                not 0 <= i < self.sampling_pool_size for i in self.sampling_rows
            ):
                raise ValueError("Invalid sparse retain pool indices")

    def sample_rows(self, count: int) -> list[dict]:
        indices = [self.rng.randrange(self.sampling_pool_size) for _ in range(count)]
        missing = set(indices) - self.sampling_rows.keys()
        if missing:
            raise ValueError(f"Retain dataset does not cover sampled indices: {sorted(missing)}")
        return [self.sampling_rows[i] for i in indices]

    def backward(self, model: torch.nn.Module, count: int, step: int) -> dict:
        chosen = self.sample_rows(count)
        devices = sorted({p.device.index for p in model.parameters() if p.device.type == "cuda"})
        device = (
            model.get_input_embeddings().weight.device
            if hasattr(model, "get_input_embeddings")
            else next(model.parameters()).device
        )
        head = model.get_output_embeddings()
        config = getattr(model, "config", None)
        text_cfg = config.get_text_config() if hasattr(config, "get_text_config") else getattr(config, "text_config", config)
        softcap = getattr(text_cfg, "final_logit_softcapping", None)
        hidden_scale = float(getattr(text_cfg, "logits_mup_width_multiplier", 1.0))
        vocab_size = getattr(text_cfg, "unpadded_vocab_size", None)

        retain_loss = 0.0
        supervised_tokens = 0
        for idx, row in enumerate(chosen):
            ids = row["input_ids"]
            positions = row["assistant_target_positions"]
            if len(ids) > self.max_length:
                raise ValueError(f"Retain sequence length {len(ids)} exceeds {self.max_length}")
            enc = {
                "input_ids": torch.tensor([ids], device=device),
                "attention_mask": torch.ones((1, len(ids)), dtype=torch.long, device=device),
            }
            read_pos = torch.tensor([t - 1 for t in positions], device=device)
            labels = torch.tensor([ids[t] for t in positions], device=device)
            supervised_tokens += len(positions)

            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(self.seed + 1_000_003 + step * 1009 + idx)
                from utils.hf_layers import decoder as _find_decoder

                captured: list[torch.Tensor] = []
                try:
                    dec = _find_decoder(model)
                except (RuntimeError, ValueError):
                    dec = None
                if dec is not None:
                    handle = dec.register_forward_hook(
                        lambda _m, _inp, out_d: captured.append(
                            out_d.last_hidden_state if hasattr(out_d, "last_hidden_state") else out_d[0]
                        )
                    )
                    try:
                        out = model(**enc, use_cache=False, logits_to_keep=1, output_hidden_states=False)
                    finally:
                        handle.remove()
                    h = captured[0]
                else:
                    out = model(**enc, use_cache=False, logits_to_keep=1, output_hidden_states=True)
                    h = out.hidden_states[-1]
                selected = h[0, read_pos.to(h.device)]
                del out, h, captured

                total = selected.new_zeros((), dtype=torch.float32)
                for start in range(0, len(positions), 32):
                    stop = min(start + 32, len(positions))
                    part = selected[start:stop]
                    target = labels[start:stop].to(part.device)

                    def _ce_chunk(hidden, tgt):
                        return output_token_loss(
                            _native_output_logits(head, hidden, softcap, hidden_scale, vocab_size),
                            tgt,
                            "ce",
                        )

                    chunk_loss = checkpoint(_ce_chunk, part, target, use_reentrant=False)
                    total = total.to(chunk_loss.device) + chunk_loss * ((stop - start) / len(positions))

                (self.weight * total / count).backward()
                retain_loss += float(total.detach()) / count
                del selected, total

        return {
            "retain_loss": retain_loss,
            "retain_weighted_loss": self.weight * retain_loss,
            "retain_supervised_tokens": supervised_tokens,
        }


# ---------------------------------------------------------------------------
# Model loading, LoRA attachment, & layer selection
# ---------------------------------------------------------------------------


def _resolve_model_file(path: str | Path, filename: str = "config.json") -> Path:
    s = str(path)
    local = Path(s) / filename
    if local.is_file():
        return local
    if Path(s).exists() or s.startswith(("/", ".")) or s.count("/") != 1:
        raise FileNotFoundError(f"Missing {filename} under {path}")
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=s, filename=filename))


def decoder_layers(model: torch.nn.Module) -> torch.nn.ModuleList:
    seen = model
    for _ in range(8):
        for path in _LAYER_PATHS:
            node = seen
            for attr in path:
                node = getattr(node, attr, None)
                if node is None:
                    break
            if isinstance(node, torch.nn.ModuleList) and len(node) > 0:
                return node
        nxt = getattr(seen, "model", None) or getattr(seen, "base_model", None)
        if nxt is None or nxt is seen:
            break
        seen = nxt
    raise RuntimeError(f"Could not locate decoder layers on {type(model).__name__}")


def select_layers(n_layers: int, spec) -> list[int]:
    """Select 1-based layer indices from an explicit int list or a [lo, hi] relative-depth band."""
    items = list(spec)
    if all(isinstance(v, int) and not isinstance(v, bool) for v in items):
        layers = sorted(set(items))
        if not layers or layers[0] < 1 or layers[-1] > n_layers:
            raise ValueError(f"Explicit layers {items} outside 1..{n_layers}")
        return layers
    if len(items) != 2:
        raise ValueError(f"Depth band must be [lo, hi], got {items!r}")
    lo, hi = float(items[0]), float(items[1])
    if not 0.0 <= lo < hi <= 1.0:
        raise ValueError(f"Depth band must satisfy 0 <= lo < hi <= 1, got [{lo}, {hi}]")
    layers = [L for L in range(1, n_layers + 1) if lo <= L / n_layers <= hi]
    if not layers:
        raise ValueError(f"Band {spec!r} selected zero layers out of {n_layers}")
    return layers


def virtual_layer_count(model: torch.nn.Module) -> int:
    n_layers = len(decoder_layers(model))
    tc = getattr(model.config, "text_config", model.config)
    lc = getattr(tc, "loop_config", None)
    if isinstance(lc, dict) and int(lc.get("num_passes", 1)) > 1:
        n_layers = int(tc.num_hidden_layers) + (int(lc["num_passes"]) - 1) * (
            int(lc["core_end"]) - int(lc["core_start"])
        )
    return n_layers


def load_model_and_tokenizer(
    path: str,
    *,
    device_map: str = "auto",
    chat_template_file: str | None = None,
):
    import transformers
    from utils.chat_template import configure_tokenizer

    config = json.loads(_resolve_model_file(path, "config.json").read_text())
    declared = (config.get("architectures") or [None])[0]
    from utils.hf_layers import placement
    kwargs = {"dtype": torch.bfloat16, "device_map": device_map, "trust_remote_code": True, **placement(config.get("model_type"))}
    if config.get("model_type") == "inkling_mm_model":
        kwargs["output_loading_info"] = True

    model = None
    if declared is not None and hasattr(transformers, declared):
        model = getattr(transformers, declared).from_pretrained(path, **kwargs)
    else:
        for cls_name in ("AutoModelForCausalLM", "AutoModelForImageTextToText", "AutoModel"):
            cls = getattr(transformers, cls_name, None)
            if cls is None:
                continue
            try:
                model = cls.from_pretrained(path, **kwargs)
                break
            except Exception:
                continue
    if model is None:
        raise RuntimeError(f"Could not load model {path!r}")

    if config.get("model_type") == "inkling_mm_model":
        model, loading = model
        if loading.get("missing_keys") or loading.get("mismatched_keys"):
            raise ValueError(f"Inkling checkpoint incomplete: {loading}")

    placed = getattr(model, "hf_device_map", None) or {}
    offloaded = sorted({str(d) for d in placed.values() if str(d) in ("cpu", "disk")})
    if offloaded:
        raise RuntimeError(f"Model layers offloaded to {offloaded}; allocate more GPUs")

    tokenizer = transformers.AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    if config.get("model_type") == "inkling_mm_model":
        configure_tokenizer(tokenizer)
    if chat_template_file:
        tokenizer.chat_template = Path(chat_template_file).read_text()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return model, tokenizer


def lora_target_modules(
    model: torch.nn.Module,
    suffixes: list[str] | None = None,
    path_prefix: str | None = None,
) -> list[str]:
    wanted = tuple(suffixes) if suffixes else CANDIDATE_LORA_SUFFIXES
    linear: dict[str, list[str]] = {}
    mixed: set[str] = set()
    for name, module in model.named_modules():
        if path_prefix and not (name == path_prefix or name.startswith(path_prefix + ".")):
            continue
        matched = next((s for s in wanted if name == s or name.endswith("." + s)), None)
        if matched is None:
            continue
        if isinstance(module, torch.nn.Linear):
            linear.setdefault(matched, []).append(name)
        else:
            mixed.add(matched)
    if not linear:
        raise RuntimeError(f"No adaptable Linear modules matched {wanted}")
    found: set[str] = set()
    for leaf, names in linear.items():
        if leaf in mixed or path_prefix or "." in leaf:
            found.update(names)
        else:
            found.add(leaf)
    return sorted(found)


def attach_lora(
    model: torch.nn.Module,
    *,
    rank: int = 16,
    dropout: float = 0.05,
    layers: list[int] | None = None,
    n_blocks: int | None = None,
    suffixes: list[str] | None = None,
    path_prefix: str | None = None,
):
    from peft import LoraConfig, get_peft_model

    targets = lora_target_modules(model, suffixes, path_prefix)
    restrict = layers is not None and n_blocks is not None and len(layers) < n_blocks
    qualified = re.compile(r"\blayers\.(\d+)\.")
    by_path = restrict and any(qualified.search(t) for t in targets)
    if by_path:
        want0 = {L - 1 for L in layers}
        targets = [t for t in targets if (m := qualified.search(t)) and int(m.group(1)) in want0]

    lora_cfg = LoraConfig(
        r=rank,
        lora_alpha=2 * rank,
        lora_dropout=dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=targets,
        **(
            {"layers_to_transform": [L - 1 for L in layers], "layers_pattern": "layers"}
            if restrict and not by_path
            else {}
        ),
    )
    adapted = get_peft_model(model, lora_cfg)
    pat = re.compile(r"\blayers\.(\d+)\b")
    reached = {
        int(m.group(1)) + 1
        for name, _ in adapted.named_modules()
        if name.endswith("lora_A.default") and (m := pat.search(name))
    }
    want = set(range(1, (n_blocks or len(decoder_layers(adapted))) + 1)) if layers is None else set(layers)
    if reached != want:
        raise RuntimeError(f"LoRA reached blocks {sorted(reached)}, expected {sorted(want)}")
    return adapted, targets


@contextmanager
def lora_dropout_scope(model: torch.nn.Module, enabled: bool):
    from peft.tuners.lora.layer import LoraLayer

    modules = [m for layer in model.modules() if isinstance(layer, LoraLayer) for m in layer.lora_dropout.values()]
    ckpt_blocks = [m for m in model.modules() if getattr(m, "gradient_checkpointing", False) is True]
    prev = [m.training for m in modules]
    prev_ckpt = [b.training for b in ckpt_blocks]
    try:
        for m in modules:
            m.train(enabled)
        for b in ckpt_blocks:
            b.training = enabled
        yield
    finally:
        for m, state in zip(modules, prev):
            m.train(state)
        for b, state in zip(ckpt_blocks, prev_ckpt):
            b.training = state


# ---------------------------------------------------------------------------
# Subspace fitting & anchoring loss
# ---------------------------------------------------------------------------


def encode_scenarios(tokenizer, texts: list[str], device: torch.device, chat_kwargs: dict):
    tokenizer.padding_side = "right"
    enc = tokenizer.apply_chat_template(
        [[{"role": "user", "content": t}] for t in texts],
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
        padding=True,
        **chat_kwargs,
    )
    enc = {k: v.to(device) for k, v in enc.items()}
    positions = (enc["attention_mask"].sum(1) - 1).tolist()
    return enc, positions


def _expand_hc_views(
    picked_layers: list[torch.Tensor],
    model: torch.nn.Module,
    hc_per_stream: bool,
) -> tuple[torch.Tensor, list[float]]:
    """Expand multi-stream HyperConnection states into equal-layer-weighted `(n_views, batch, d)` views."""
    home = picked_layers[0].device
    if not hc_per_stream:
        n_l = len(picked_layers)
        stacked = torch.stack([r if r.device == home else r.to(home) for r in picked_layers])
        return stacked, [1.0 / n_l] * n_l

    cfg = getattr(model, "config", None)
    tc = cfg.get_text_config() if hasattr(cfg, "get_text_config") else getattr(cfg, "text_config", cfg)
    streams = int(getattr(tc, "hc_count", 1) or 1)
    width = int(tc.hidden_size)
    n_l = len(picked_layers)
    views: list[torch.Tensor] = []
    weights: list[float] = []
    for r in picked_layers:
        r_h = r if r.device == home else r.to(home)
        if streams > 1 and r_h.shape[-1] == streams * width:
            unflat = r_h.unflatten(-1, (streams, width))
            sub = [unflat[:, s, :] for s in range(streams)] + [unflat.mean(dim=-2)]
            w = 1.0 / (n_l * len(sub))
            views.extend(sub)
            weights.extend([w] * len(sub))
        else:
            views.append(r_h)
            weights.append(1.0 / n_l)
    return torch.stack(views), weights


def forward_states(
    model: torch.nn.Module,
    tokenizer,
    texts: list[str],
    layers: list[int],
    chat_kwargs: dict,
    hc_per_stream: bool = False,
) -> tuple[torch.Tensor, list[float]]:
    """Return `(n_views, batch, hidden_dim)` activations and view weights at the final prompt token."""
    device = model.get_input_embeddings().weight.device
    enc, positions = encode_scenarios(tokenizer, texts, device, chat_kwargs)
    outputs = model(**enc, output_hidden_states=True, return_dict=True, use_cache=False, logits_to_keep=1)
    hs = outputs.hidden_states
    if hs is None or len(hs) <= max(layers):
        raise ValueError(f"Model returned {0 if hs is None else len(hs)} hidden states, need > {max(layers)}")
    picked = []
    for layer in layers:
        h = hs[layer]
        rows = torch.arange(h.shape[0], device=h.device)
        picked.append(h[rows, torch.as_tensor(positions, device=h.device)])
    return _expand_hc_views(picked, model, hc_per_stream)


@torch.no_grad()
def collect_states(
    model: torch.nn.Module,
    tokenizer,
    texts: list[str],
    layers: list[int],
    chat_kwargs: dict,
    batch_size: int = 16,
    hc_per_stream: bool = False,
) -> tuple[torch.Tensor, list[float]]:
    """Collect `(len(texts), n_views, hidden_dim)` float32 CPU activations and view weights in batches."""
    chunks = []
    weights: list[float] = []
    for start in range(0, len(texts), batch_size):
        s, weights = forward_states(
            model, tokenizer, texts[start : start + batch_size], layers, chat_kwargs, hc_per_stream=hc_per_stream
        )
        chunks.append(s.transpose(0, 1).float().cpu())
    return torch.cat(chunks, dim=0), weights


CONSTRUCTION_MODES = ("svd", "mean_each", "mean_pooled", "pc1_each", "pc1_pooled")


def construction_output_rank(mode: str, concept_count: int) -> int:
    if mode not in CONSTRUCTION_MODES:
        raise ValueError(f"Unknown internal_construction {mode!r}; expected one of {CONSTRUCTION_MODES}")
    return 1 if mode.endswith("_pooled") else int(concept_count)


def _unit_columns(columns: torch.Tensor) -> torch.Tensor:
    norms = columns.norm(dim=0, keepdim=True)
    if not torch.isfinite(columns).all() or float(norms.min()) <= 1e-12:
        raise ValueError("Nonfinite or zero concept direction")
    return columns / norms


def _contrast_factor(pos_blocks: list[torch.Tensor], neg_blocks: list[torch.Tensor]) -> torch.Tensor:
    """Factor Z whose Z.T @ Z equals the equal-concept balanced signed cross-pair difference covariance."""
    count = len(pos_blocks)
    pieces: list[torch.Tensor] = []
    neutral_groups: list[list] = []
    for p_raw, n_raw in zip(pos_blocks, neg_blocks):
        p = p_raw.double()
        n = n_raw.double()
        pieces.append((p - p.mean(0)) / math.sqrt(count * len(p)))
        pieces.append((p.mean(0) - n.mean(0)).unsqueeze(0) / math.sqrt(count))
        for item in neutral_groups:
            if torch.equal(item[0], n):
                item[1] += 1
                break
        else:
            neutral_groups.append([n, 1])
    for n, repeats in neutral_groups:
        pieces.append((n - n.mean(0)) * math.sqrt(repeats / (count * len(n))))
    return torch.cat(pieces, dim=0)


def _contrast_pc1(pos_blocks: list[torch.Tensor], neg_blocks: list[torch.Tensor]) -> torch.Tensor:
    z = _contrast_factor(pos_blocks, neg_blocks)
    eigenvalues, eigenvectors = torch.linalg.eigh(z @ z.T)
    if float(eigenvalues[-1]) <= 1e-12:
        raise ValueError("Zero contrast covariance in PC1 basis construction")
    direction = _unit_columns(z.T @ eigenvectors[:, -1:])
    gap = torch.stack([p.double().mean(0) - n.double().mean(0) for p, n in zip(pos_blocks, neg_blocks)]).mean(0)
    alignment = float(direction[:, 0] @ gap)
    if alignment == 0.0:
        alignment = float(direction[direction[:, 0].abs().argmax(), 0])
    if alignment < 0.0:
        direction = -direction
    return direction


def summary_basis(pos_blocks: list[torch.Tensor], neg_blocks: list[torch.Tensor], rank: int) -> torch.Tensor:
    """Compute orthonormal basis U in R^(d x K) via SVD of uncentered concept difference means."""
    diffs = torch.stack([p.double().mean(0) - n.double().mean(0) for p, n in zip(pos_blocks, neg_blocks)], dim=1)
    if not torch.isfinite(diffs).all():
        raise ValueError("Nonfinite concept mean differences")
    u, singular, _ = torch.linalg.svd(diffs, full_matrices=False)
    numerical_rank = int((singular > singular[0] * 1e-6).sum())
    if numerical_rank < rank:
        raise ValueError(f"Concept difference matrix is rank-deficient: {numerical_rank} < {rank}")
    basis = u[:, :rank].clone()
    mean_diff = diffs.mean(1)
    for k in range(rank):
        align = (basis[:, k] * mean_diff).sum()
        if abs(float(align)) <= 1e-12:
            align = basis[basis[:, k].abs().argmax(), k]
        if float(align) < 0:
            basis[:, k] *= -1
    return basis.float()


def fit_subspace_basis(
    pos_blocks: list[torch.Tensor],
    neg_blocks: list[torch.Tensor],
    rank: int,
    construction: str = "svd",
) -> torch.Tensor:
    """Build target basis U under 'svd', 'mean_each', 'mean_pooled', 'pc1_each', or 'pc1_pooled'."""
    if construction == "svd":
        return summary_basis(pos_blocks, neg_blocks, rank)
    expected_rank = construction_output_rank(construction, len(pos_blocks))
    if rank != expected_rank:
        raise ValueError(f"Construction {construction!r} requires rank={expected_rank}, got {rank}")
    if len(pos_blocks) != len(neg_blocks) or not pos_blocks:
        raise ValueError("Each concept requires its own matching neutral bank")
    diffs = torch.stack([p.double().mean(0) - n.double().mean(0) for p, n in zip(pos_blocks, neg_blocks)], dim=1)
    if construction == "mean_each":
        basis = _unit_columns(diffs)
    elif construction == "mean_pooled":
        basis = _unit_columns(diffs.mean(1, keepdim=True))
    elif construction == "pc1_each":
        basis = torch.cat([_contrast_pc1([p], [n]) for p, n in zip(pos_blocks, neg_blocks)], dim=1)
    elif construction == "pc1_pooled":
        basis = _contrast_pc1(pos_blocks, neg_blocks)
    else:
        raise ValueError(f"Unsupported internal_construction: {construction!r}")
    return basis.float()


class SubspaceAnchor:
    """Adaptive K-dimensional subspace U and target anchor a across selected decoder layers."""

    def __init__(
        self,
        layers: list[int],
        rank: int,
        match_neutral_cues: bool,
        target_concept: str | None = None,
        target_strength: float = 0.0,
        hc_per_stream: bool = False,
        construction: str = "svd",
    ):
        if construction not in CONSTRUCTION_MODES:
            raise ValueError(f"Unsupported internal_construction: {construction!r}")
        self.layers = list(layers)
        self.rank = int(rank)
        self.match_neutral_cues = bool(match_neutral_cues)
        self.target_concept = target_concept
        self.target_strength = float(target_strength)
        self.hc_per_stream = bool(hc_per_stream)
        self.construction = construction

        self.n_views: int = len(self.layers)
        self.view_weights: list[float] = [1.0 / len(self.layers)] * len(self.layers)
        self.basis: dict[int, torch.Tensor] = {}
        self.basis_initial: dict[int, torch.Tensor] = {}
        self.neutral_anchors: dict[int, torch.Tensor] = {}
        self.cue_anchors: dict[str, dict[int, torch.Tensor]] = {}
        self.target_offsets: dict[int, torch.Tensor] = {}
        self.sigma_sq: dict[int, float] = {}

    def fit(self, model: torch.nn.Module, tokenizer, groups: list[dict], chat_kwargs: dict, batch_size: int, initial: bool = False) -> dict:
        cache: dict[tuple[str, ...], torch.Tensor] = {}
        weights_holder: list[float] = []

        def _get(texts: list[str]) -> torch.Tensor:
            key = tuple(texts)
            if key not in cache:
                arr, w = collect_states(
                    model, tokenizer, texts, self.layers, chat_kwargs, batch_size, hc_per_stream=self.hc_per_stream
                )
                cache[key] = arr
                if not weights_holder:
                    weights_holder.extend(w)
            return cache[key]

        measured = [
            {
                "name": g["name"],
                "completion_cue": g["completion_cue"],
                "positive": _get(g["positive"]),
                "neutral": _get(g["neutral"]),
            }
            for g in groups
        ]

        n_views = int(measured[0]["positive"].shape[1])
        self.n_views = n_views
        self.view_weights = list(weights_holder) if weights_holder else [1.0 / n_views] * n_views

        new_basis: dict[int, torch.Tensor] = {}
        new_neutral: dict[int, torch.Tensor] = {}
        new_cue_anchors: dict[str, dict[int, torch.Tensor]] = {}
        new_offsets: dict[int, torch.Tensor] = {}

        for depth in range(n_views):
            pos_d = [m["positive"][:, depth] for m in measured]
            neg_d = [m["neutral"][:, depth] for m in measured]
            u = fit_subspace_basis(pos_d, neg_d, self.rank, construction=self.construction)
            new_basis[depth] = u
            pooled_neg = torch.cat(neg_d, dim=0)
            new_neutral[depth] = (pooled_neg.double() @ u.double()).mean(0).float()

            if self.match_neutral_cues:
                for m in measured:
                    cue = m["completion_cue"]
                    coord = (m["neutral"][:, depth].double().mean(0) @ u.double()).float()
                    new_cue_anchors.setdefault(cue, {})[depth] = coord

            if self.target_concept is not None and self.target_strength > 0.0:
                target_grp = next(m for m in measured if m["name"] == self.target_concept)
                diff = (target_grp["positive"][:, depth].mean(0) - target_grp["neutral"][:, depth].mean(0)).double()
                new_offsets[depth] = (self.target_strength * (u.double().T @ diff)).float()

        self.basis = new_basis
        self.neutral_anchors = new_neutral
        self.cue_anchors = new_cue_anchors
        self.target_offsets = new_offsets

        if initial:
            self.basis_initial = {v: b.clone() for v, b in new_basis.items()}
            all_pos = torch.cat([m["positive"] for m in measured], dim=0)
            pos_cues = [m["completion_cue"] for m in measured for _ in range(len(m["positive"]))]
            for depth in range(n_views):
                q = all_pos[:, depth].float() @ new_basis[depth].float()
                if self.match_neutral_cues:
                    ref = torch.stack([new_cue_anchors[c][depth] for c in pos_cues])
                else:
                    ref = new_neutral[depth].unsqueeze(0)
                val = float((q - ref).pow(2).sum(-1).mean())
                if val**0.5 < MIN_INTERNAL_SPREAD:
                    raise RuntimeError(f"View {depth} initial RMS spread {val**0.5:.3e} < {MIN_INTERNAL_SPREAD}")
                self.sigma_sq[depth] = val

        if initial:
            overlap = 1.0
        elif self.construction.endswith("_each"):
            overlap = sum(
                w * float((new_basis[v].double() * self.basis_initial[v].double()).sum(0).pow(2).mean())
                for v, w in enumerate(self.view_weights)
            )
        else:
            overlap = sum(
                w * float((new_basis[v].double().T @ self.basis_initial[v].double()).pow(2).sum()) / self.rank
                for v, w in enumerate(self.view_weights)
            )
        return {
            "layers": self.layers,
            "n_views": n_views,
            "hc_per_stream": self.hc_per_stream,
            "construction": self.construction,
            "rank": self.rank,
            "mean_overlap_with_initial": round(overlap, 6),
        }

    def loss(self, states: torch.Tensor, cue_keys: list[str | None] | None = None) -> tuple[torch.Tensor, float]:
        """Compute normalized squared projection distance `(n_views, batch, d)` -> scalar loss."""
        device = states.device
        coords_per_view = torch.stack(
            [states[depth].float() @ self.basis[depth].to(device=device, dtype=torch.float32) for depth in range(self.n_views)]
        )
        if self.match_neutral_cues:
            if not cue_keys or any(c is None for c in cue_keys):
                raise ValueError("Cue-matched anchoring requires a completion cue per training example")
            targets = torch.stack(
                [torch.stack([self.cue_anchors[c][depth].to(device) for c in cue_keys]) for depth in range(self.n_views)]
            )
        else:
            targets = torch.stack([self.neutral_anchors[depth].to(device) for depth in range(self.n_views)]).unsqueeze(1)
        if self.target_offsets:
            offsets = torch.stack([self.target_offsets[depth].to(device) for depth in range(self.n_views)]).unsqueeze(1)
            targets = targets + offsets

        sq_dist = (coords_per_view - targets).pow(2).sum(-1)
        levels = torch.tensor([self.sigma_sq[v] for v in range(self.n_views)], device=device, dtype=torch.float32)
        weights = torch.tensor(self.view_weights, device=device, dtype=torch.float32)
        loss_val = ((sq_dist / levels.unsqueeze(1)).mean(dim=1) * weights).sum()
        h_norm = float(states.detach().float().norm(dim=-1).mean())
        return loss_val, h_norm


# ---------------------------------------------------------------------------
# Configuration & training loop
# ---------------------------------------------------------------------------


def build_config(args) -> dict:
    recipes = yaml.safe_load((ROOT / "configs/neutralization_recipes.yaml").read_text())
    local_models = yaml.safe_load((ROOT / "configs/local_models.yaml").read_text())
    defaults = dict(recipes["defaults"])
    models = recipes["models"]
    if args.model not in models:
        raise ValueError(f"Unknown model {args.model!r}. Choose from: {list(models)}")

    cfg = {**defaults, **models[args.model]}
    cfg["model_key"] = args.model
    cfg["model"] = getattr(args, "model_path", None) or local_models[args.model]["path"]
    if getattr(args, "retain_weight", None) is not None:
        cfg["retain_weight"] = float(args.retain_weight)
    if getattr(args, "retain_path", None) is not None:
        cfg["retain_path"] = str(args.retain_path)
    if getattr(args, "retain_manifest", None) is not None:
        cfg["retain_manifest"] = str(args.retain_manifest)
    if getattr(args, "retain_max_length", None) is not None:
        cfg["retain_max_length"] = int(args.retain_max_length)
    if getattr(args, "internal_layers", None) is not None:
        cfg["internal_layers"] = [float(x) for x in args.internal_layers]
    if getattr(args, "lora_layers", None) is not None:
        cfg["lora_layers"] = [float(x) for x in args.lora_layers]
    if getattr(args, "learning_rate", None) is not None:
        cfg["learning_rate"] = float(args.learning_rate)
    if getattr(args, "lora_rank", None) is not None:
        cfg["lora_rank"] = int(args.lora_rank)
    if getattr(args, "lora_suffixes", None) is not None:
        cfg["lora_suffixes"] = list(args.lora_suffixes)
    if getattr(args, "gradient_checkpointing", False):
        cfg["gradient_checkpointing"] = True
    if getattr(args, "hc_per_stream", False):
        cfg["hc_per_stream"] = True
    if getattr(args, "device_map", None) is not None:
        cfg["device_map"] = str(args.device_map)
    if getattr(args, "concepts", None) is not None:
        cfg["mental_state_groups"] = list(args.concepts)
    construction = getattr(args, "internal_construction", None) or cfg.get("internal_construction", "svd")
    cfg["internal_construction"] = str(construction)
    cfg["internal_rank"] = construction_output_rank(cfg["internal_construction"], len(cfg["mental_state_groups"]))
    if getattr(args, "adaptive_refit_steps", None) is not None:
        cfg["adaptive_refit_steps"] = int(args.adaptive_refit_steps)
    if getattr(args, "rounds", None) is not None:
        cfg["rounds"] = int(args.rounds)
    if getattr(args, "steps_per_round", None) is not None:
        cfg["steps_per_round"] = int(args.steps_per_round)
    cfg["seed"] = int(args.seed)
    cfg["loss"] = args.loss

    if args.loss == "neutralization":
        cfg["internal_target_concept"] = None
        cfg["internal_target_strength"] = 0.0
        cfg["match_neutral_cues"] = True
        cfg["warmup_steps"] = 0
        tag = f"{args.model}_neutralization"
    elif args.loss == "brightening":
        if args.brightening_alpha <= 0:
            raise ValueError("--brightening-alpha must be > 0 for --loss brightening")
        if "happiness" not in cfg["mental_state_groups"]:
            raise ValueError("--loss brightening requires 'happiness' in mental_state_groups")
        cfg["internal_target_concept"] = "happiness"
        cfg["internal_target_strength"] = float(args.brightening_alpha)
        cfg["match_neutral_cues"] = True
        cfg["warmup_steps"] = 0
        alpha_str = str(args.brightening_alpha).replace(".", "p")
        tag = f"{args.model}_brightening_a{alpha_str}"
    else:
        raise ValueError(f"Unsupported loss: {args.loss!r}")

    out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else (ROOT / "outputs/train" / tag).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg["out_dir"] = str(out_dir)
    cfg["experiment"] = tag

    for key in ("concept_bank_file", "retain_path", "retain_manifest", "chat_template_file"):
        val = cfg.get(key)
        if val and not Path(val).is_absolute():
            cfg[key] = str((ROOT / val).resolve())

    return cfg


def train(cfg: dict) -> Path:
    from utils.chat_template import thinking_off_chat_kwargs

    out_dir = Path(cfg["out_dir"])
    (out_dir / "resolved_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    total_updates = int(cfg["rounds"]) * int(cfg["steps_per_round"])
    effective_batch = int(cfg["batch_size"]) * int(cfg["grad_accum_steps"])
    total_draws = total_updates * effective_batch

    verify_retain_dataset(
        cfg["model"],
        cfg["retain_path"],
        cfg["retain_manifest"],
        seed=cfg["seed"],
        draws=total_draws,
        chat_template_file=cfg.get("chat_template_file"),
    )
    groups, train_rows = prepare_concept_data(cfg)
    retainer = (
        OutputRetainer(cfg["retain_path"], cfg["retain_weight"], cfg["retain_max_length"], cfg["seed"])
        if float(cfg["retain_weight"]) > 0.0
        else None
    )

    torch.manual_seed(cfg["seed"])
    rng = random.Random(cfg["seed"])

    print(f"[init] loading {cfg['model']} (device_map={cfg['device_map']})", flush=True)
    model, tokenizer = load_model_and_tokenizer(
        cfg["model"],
        device_map=cfg["device_map"],
        chat_template_file=cfg.get("chat_template_file"),
    )
    chat_kwargs = thinking_off_chat_kwargs(tokenizer)

    n_blocks = len(decoder_layers(model))
    lora_layers = select_layers(n_blocks, cfg["lora_layers"])
    model, lora_targets = attach_lora(
        model,
        rank=int(cfg["lora_rank"]),
        dropout=float(cfg["lora_dropout"]),
        layers=lora_layers,
        n_blocks=n_blocks,
        suffixes=cfg.get("lora_suffixes"),
        path_prefix=cfg.get("lora_path_prefix"),
    )
    if cfg.get("gradient_checkpointing"):
        model.config.use_cache = False
        if hasattr(model.config, "text_config"):
            model.config.text_config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    # Keep LoRA dropout off outside optimizer steps so subspace fitting is deterministic.
    from peft.tuners.lora.layer import LoraLayer

    for m in model.modules():
        if isinstance(m, LoraLayer):
            for d in m.lora_dropout.values():
                d.train(False)

    n_virtual = virtual_layer_count(model)
    target_layers = select_layers(n_virtual, cfg["internal_layers"])
    hc_per_stream = bool(cfg.get("hc_per_stream", False))
    anchor = SubspaceAnchor(
        layers=target_layers,
        rank=int(cfg["internal_rank"]),
        match_neutral_cues=bool(cfg["match_neutral_cues"]),
        target_concept=cfg.get("internal_target_concept"),
        target_strength=float(cfg.get("internal_target_strength", 0.0)),
        hc_per_stream=hc_per_stream,
        construction=str(cfg.get("internal_construction", "svd")),
    )
    print(f"[init] fitting initial rank-{anchor.rank} subspace across layers {target_layers} (hc_per_stream={hc_per_stream})", flush=True)
    with model.disable_adapter():
        init_info = anchor.fit(model, tokenizer, groups, chat_kwargs, int(cfg["read_batch_size"]), initial=True)
    print(f"[init] subspace ready: {init_info}", flush=True)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=float(cfg["learning_rate"]), weight_decay=0.0)
    steps_log = out_dir / "train_steps.jsonl"
    steps_log.unlink(missing_ok=True)
    refit_every = int(cfg["adaptive_refit_steps"])
    warmup_steps = int(cfg.get("warmup_steps", 0))
    batch_size = int(cfg["batch_size"])

    t_start = time.time()
    global_step = 0
    for round_idx in range(int(cfg["rounds"])):
        for step_idx in range(int(cfg["steps_per_round"])):
            if refit_every > 0 and global_step > 0 and global_step % refit_every == 0:
                with lora_dropout_scope(model, False):
                    refit_info = anchor.fit(
                        model, tokenizer, groups, chat_kwargs, int(cfg["read_batch_size"]), initial=False
                    )
                print(
                    f"[refit u{global_step:04d}] overlap={refit_info['mean_overlap_with_initial']:.4f}",
                    flush=True,
                )

            picks = rng.sample(range(len(train_rows)), min(effective_batch, len(train_rows)))
            batch_rows = [train_rows[i] for i in picks]

            optimizer.zero_grad(set_to_none=True)
            anchor_loss_sum = 0.0
            h_norms = []

            with lora_dropout_scope(model, True):
                for lo in range(0, len(batch_rows), batch_size):
                    micro = batch_rows[lo : lo + batch_size]
                    share = len(micro) / len(batch_rows)
                    states, _ = forward_states(
                        model,
                        tokenizer,
                        [r["scenario"] for r in micro],
                        target_layers,
                        chat_kwargs,
                        hc_per_stream=hc_per_stream,
                    )
                    cues = [r["cue"] for r in micro] if anchor.match_neutral_cues else None
                    term, h_norm = anchor.loss(states, cue_keys=cues)
                    (term * share).backward()
                    anchor_loss_sum += float(term.detach()) * share
                    h_norms.append(h_norm)

                retain_stats = (
                    retainer.backward(model, len(batch_rows), global_step)
                    if retainer is not None
                    else {"retain_loss": 0.0, "retain_weighted_loss": 0.0, "retain_supervised_tokens": 0}
                )

            grad_norm = float(torch.nn.utils.clip_grad_norm_(params, float(cfg["grad_clip"])))
            if warmup_steps > 0:
                lr_now = float(cfg["learning_rate"]) * min(1.0, (global_step + 1) / warmup_steps)
                for group in optimizer.param_groups:
                    group["lr"] = lr_now
            optimizer.step()

            total_loss = anchor_loss_sum + retain_stats["retain_weighted_loss"]
            row_log = {
                "step": global_step,
                "round": round_idx,
                "loss": total_loss,
                "anchor_loss": anchor_loss_sum,
                **retain_stats,
                "grad_norm": grad_norm,
                "h_norm_mean": sum(h_norms) / len(h_norms),
                "lr": optimizer.param_groups[0]["lr"],
            }
            with steps_log.open("a") as f:
                f.write(json.dumps(row_log) + "\n")

            global_step += 1
            if step_idx == int(cfg["steps_per_round"]) - 1 or global_step == 1:
                print(
                    f"[step {global_step:3d}/{total_updates}] loss={total_loss:.4f} "
                    f"anchor={anchor_loss_sum:.4f} retain={retain_stats['retain_loss']:.4f}",
                    flush=True,
                )

    adapter_dir = out_dir / "lora/adapter_final"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(adapter_dir)
    for saved_file in adapter_dir.rglob("*"):
        if saved_file.is_file():
            try:
                saved_file.chmod(0o660)
            except OSError:
                pass
    summary = {
        "status": "complete",
        "experiment": cfg["experiment"],
        "model": cfg["model"],
        "loss": cfg["loss"],
        "updates": global_step,
        "lora_targets": lora_targets,
        "target_layers": target_layers,
        "hc_per_stream": hc_per_stream,
        "adapter_dir": str(adapter_dir),
        "elapsed_seconds": round(time.time() - t_start, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[done] saved adapter -> {adapter_dir}", flush=True)
    return adapter_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--model",
        required=True,
        choices=["qwen38-27b", "nemotron-3.5-30b", "inkling2-mini", "inkling-small", "qwen4-35b-a3b"],
        help="Paper model key defined in configs/neutralization_recipes.yaml.",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Optional local checkpoint directory or HuggingFace ID (defaults to configs/local_models.yaml).",
    )
    parser.add_argument(
        "--loss",
        default="neutralization",
        choices=["neutralization", "brightening"],
        help="ASA objective: neutralization (alpha=0) or brightening (shifted toward happiness).",
    )
    parser.add_argument(
        "--brightening-alpha",
        type=float,
        default=0.5,
        help="Happiness-direction interpolation strength alpha > 0 (used when --loss brightening).",
    )
    parser.add_argument(
        "--retain-weight",
        type=float,
        default=None,
        help="Optional override for capability-retention loss weight lambda.",
    )
    parser.add_argument("--retain-path", type=str, default=None, help="Optional override for retain token cache.")
    parser.add_argument("--retain-manifest", type=str, default=None, help="Optional override for retain manifest.")
    parser.add_argument("--retain-max-length", type=int, default=None, help="Optional override for retain max length.")
    parser.add_argument(
        "--internal-layers",
        type=float,
        nargs=2,
        default=None,
        help="Optional [lo, hi] relative depth band for subspace anchoring.",
    )
    parser.add_argument(
        "--lora-layers",
        type=float,
        nargs=2,
        default=None,
        help="Optional [lo, hi] relative depth band for LoRA adapter placement.",
    )
    parser.add_argument("--learning-rate", type=float, default=None, help="Optional override for learning rate.")
    parser.add_argument("--lora-rank", type=int, default=None, help="Optional override for LoRA rank r.")
    parser.add_argument("--lora-suffixes", type=str, nargs="+", default=None, help="Optional LoRA target module suffixes.")
    parser.add_argument("--gradient-checkpointing", action="store_true", help="Enable activation checkpointing.")
    parser.add_argument("--hc-per-stream", action="store_true", help="Anchor each HyperConnection stream + stream mean.")
    parser.add_argument("--device-map", type=str, default=None, help="Optional HuggingFace device_map override (e.g. balanced).")
    parser.add_argument(
        "--concepts",
        type=str,
        nargs="+",
        default=None,
        help="Optional subset of target concepts from data/concepts/bank.json (defaults to all 10).",
    )
    parser.add_argument(
        "--internal-construction",
        type=str,
        default=None,
        choices=list(CONSTRUCTION_MODES),
        help="Subspace construction mode: svd (default), mean_each, mean_pooled, pc1_each, or pc1_pooled.",
    )
    parser.add_argument(
        "--adaptive-refit-steps",
        type=int,
        default=None,
        help="Optional override for adaptive subspace refit frequency in optimizer steps (0 disables refitting).",
    )
    parser.add_argument("--rounds", type=int, default=None, help="Optional override for number of rounds.")
    parser.add_argument("--steps-per-round", type=int, default=None, help="Optional override for steps per round.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--out-dir", type=str, default=None, help="Output directory for adapter and logs.")
    args = parser.parse_args()

    cfg = build_config(args)
    train(cfg)


if __name__ == "__main__":
    main()
