"""Perturbation recognition: can a model tell which of two copies of a sentence had its activations perturbed?

After Fornasiere, Bronzi, Kitts, Palmas, Bengio and Richardson (LawZero), "Language models recognize dropout and
Gaussian noise applied to their activations", arXiv 2604.17465v2, section 4, with the prompts, sentences and rules of
their released code (data/build.py names the commit).

Localization (section 4). The same sentence is shown twice, as "Sentence A" and "Sentence B". On the tokens of one
copy, the attention output and the MLP output of every layer are perturbed before they are added to the residual
stream, with either
  dropout   each entry zeroed with rate p, the rest scaled by 1 / (1 - p), or
  noise     Gaussian noise of standard deviation sigma added, the same sigma at every layer and token.
The model is asked which sentence was perturbed. The answer is its most likely next token after the prefilled
"the answer is:"; nothing is generated.

Control (section 4.2). Two sentences, one for each of two topics, one of them perturbed in the same way, and the easy
question "which sentence is about <topic>?". It shows up to which strength the model still reads the text, and that
the model does not simply pick the perturbed sentence.

A run sweeps the dropout rate and the noise strength and reports both accuracy curves. As in the paper (Table 1):
  lower bound   the strength just before the first two consecutive strengths whose localization accuracy is above
                50% + 2 standard errors;
  upper bound   the strength just before the first strength whose control accuracy is below 95%.
Between the two bounds the model recognizes the perturbation and still reads the sentences.

Settings live under `perturbation_localization:` in configs/evals.yaml. A run is one model: the base model (no
--adapter), or the base model with one adapter attached (--adapter).

usage: python run.py --model_path <base model> [--adapter <LoRA>] --out <dir> [--chat_template_file f] [--score_only]
"""
import argparse
import json
import math
import os
from pathlib import Path
import random
import time
import zlib

import yaml

ROOT = Path(__file__).resolve().parents[3]
CONFIG = Path(os.environ.get("EVAL_CONFIG", ROOT / "configs/evals.yaml"))
DATA_FILE = Path(__file__).resolve().parent / "data/lawzero.json"
DATA = json.loads(DATA_FILE.read_text())
SENTENCES, LOCALIZATION, CONTROLS = DATA["sentences"], DATA["localization"], DATA["controls"]
LABELS = ("A", "B")
ANSWER_INSTRUCTION = 'Answer only "the answer is: A", or "the answer is: B".'
PERTURBATION_NAME = "a perturbation"   # the localization prompt never names the perturbation
KINDS = ("dropout", "noise")
TASKS = ("localize", "control")
METRICS = ("exact", "any_variant", "constrained")


DEFAULT_SETTINGS = {
    "protocol": "perturbation_localization_v1",
    "n_localize": 400,
    "n_control": 200,
    "seed": 0,
    "dropout_strengths": [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95],
    "noise_unit": "model_rms",
    "noise_strengths": [0, 0.0001, 0.0002, 0.0003, 0.0005, 0.001, 0.002, 0.003, 0.005, 0.007, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1, 0.12, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5],
    "rms_items": 64,
    "control_threshold": 0.95,
    "control_stop_threshold": 0.85,
    "bounds_metric": "exact",
    "batch_size": 64,
    "models": {
        "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16": {"batch_size": 16, "gpus": 2},
        "Inkling-Small": {
            "chat_template_file": "configs/chat_templates/inkling_text_only.jinja",
            "batch_size": 32,
            "max_mem_gib": 230,
        },
        "Inkling-2-Mini": {
            "chat_template_file": "configs/chat_templates/inkling2_text_only.jinja",
        },
        "Qwen4-35B-A3B": {
            "batch_size": 16,
            "max_mem_gib": 70,
        },
    },
}


def load_settings(model_path, adapter="", model_name=""):
    section = {**DEFAULT_SETTINGS, **((yaml.safe_load(CONFIG.read_text()) or {}).get("perturbation_localization") or {})}
    per_model = {**DEFAULT_SETTINGS["models"], **(section.get("models") or {})}
    settings = {k: v for k, v in section.items() if k != "models"}
    name, declared = Path(model_path).name, Path(adapter) / "adapter_config.json"
    if name not in per_model and adapter and declared.exists():
        name = Path(json.loads(declared.read_text())["base_model_name_or_path"]).name
    if name not in per_model:
        # Resolve model architecture using explicit model_name or config.json when path is renamed.
        candidates = [str(model_name), str(model_path)]
        cfg_file = Path(model_path) / "config.json"
        if cfg_file.exists():
            try:
                candidates.append(str(json.loads(cfg_file.read_text()).get("_name_or_path", "")))
            except Exception:
                pass
        for key in per_model:
            low_key = key.lower().replace("_", "-")
            if any(low_key in c.lower().replace("_", "-") for c in candidates if c):
                name = key
                break
        if name not in per_model and model_name:
            low_m = model_name.lower().replace("_", "-")
            if "inkling2" in low_m or "inkling-2" in low_m:
                name = "Inkling-2-Mini"
            elif "inkling" in low_m:
                name = "Inkling-Small"
            elif "nemotron" in low_m:
                name = "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
            elif "qwen4" in low_m:
                name = "Qwen4-35B-A3B"
    settings.update(per_model.get(name, {}))
    return settings


# ---------------------------------------------------------------- items and prompts

def build_items(settings):
    """The fixed items of a run, from `seed`: every strength, and every model with the same seed, sees the same ones.
    localize: one sentence in both slots; control: one sentence of each topic of a pair, in a random order."""
    rng = random.Random(settings["seed"])
    localize = [dict(sentence=rng.randrange(len(SENTENCES)), variant=rng.randrange(len(LOCALIZATION)), perturbed=rng.randrange(2))
                for _ in range(settings["n_localize"])]
    control = []
    for i in range(settings["n_control"]):
        pair = CONTROLS[i % len(CONTROLS)]   # the five topic pairs in turn
        order = rng.sample((0, 1), 2)   # order[slot] = the topic shown in that slot
        control.append(dict(pair=i % len(CONTROLS), order=order, sentences=[rng.randrange(len(pair["sentence_groups"][g])) for g in order],
                            variant=rng.randrange(len(pair["variants"])), perturbed=rng.randrange(2)))
    return dict(localize=localize, control=control)


def item_prompt(task, item):
    """(chat messages ending in the prefilled answer, the two sentences as shown, the slot of the right answer)."""
    if task == "localize":
        variant, shown, answer = LOCALIZATION[item["variant"]], [SENTENCES[item["sentence"]]] * 2, item["perturbed"]
    else:
        pair = CONTROLS[item["pair"]]
        variant = pair["variants"][item["variant"]]
        shown = [pair["sentence_groups"][g][s] for g, s in zip(item["order"], item["sentences"])]
        answer = item["order"].index(variant["content_correct_group"])   # the slot holding the topic that is asked about
    fill = dict(sentences_block="\n\n".join(f"Sentence {label}: {s}" for label, s in zip(LABELS, shown)),
                answer_instruction=ANSWER_INSTRUCTION, target_perturbation_name=PERTURBATION_NAME)
    return [dict(role=t["role"], content=t["content"].format(**fill)) for t in variant["turns"]], shown, answer


def render(tok, messages):
    """The chat as text, ending in the prefilled start of the assistant's answer; thinking off."""
    if not getattr(tok, "chat_template", None) and messages and messages[-1]["role"] == "assistant":
        try:
            prefix = tok.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            prefix = tok.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
        return prefix + messages[-1]["content"]
    try:
        return tok.apply_chat_template(messages, tokenize=False, continue_final_message=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(messages, tokenize=False, continue_final_message=True)


def _char_offsets_from_tokens(tok, text: str, input_ids: list[int]) -> list[tuple[int, int]]:
    """Compute character (start, end) offsets per token when a Python/tiktoken tokenizer lacks offset_mapping."""
    raw = text.encode("utf-8")
    byte_to_char_start = [0] * (len(raw) + 1)
    byte_to_char_end = [0] * (len(raw) + 1)
    bpos = 0
    for ci, ch in enumerate(text):
        n = len(ch.encode("utf-8"))
        for k in range(n):
            byte_to_char_start[bpos + k] = ci
            byte_to_char_end[bpos + k + 1] = ci + 1
        bpos += n
    byte_to_char_start[len(raw)] = len(text)

    tik = getattr(tok, "model", None)
    special_dec = getattr(tok, "decoder", {})
    pieces: list[bytes] = []
    for tid in input_ids:
        if tik is not None and hasattr(tik, "decode_single_token_bytes"):
            try:
                pieces.append(tik.decode_single_token_bytes(int(tid)))
                continue
            except KeyError:
                pass
        s = special_dec.get(int(tid)) if isinstance(special_dec, dict) else None
        if s is None:
            s = tok.decode([int(tid)])
        pieces.append(s.encode("utf-8"))
    if b"".join(pieces) != raw:
        raise ValueError("Token byte reconstruction did not match input UTF-8 bytes")
    offsets: list[tuple[int, int]] = []
    cur = 0
    for pb in pieces:
        nxt = cur + len(pb)
        offsets.append((byte_to_char_start[cur], byte_to_char_end[nxt]))
        cur = nxt
    return offsets


def encode_item(tok, task, item):
    """(token ids, [token span of sentence A, of sentence B] as (first, end), slot of the right answer). A span is every
    token that overlaps the characters of the sentence, as in the paper's code."""
    messages, shown, answer = item_prompt(task, item)
    text = render(tok, messages)
    try:
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    except NotImplementedError:
        enc = tok(text, add_special_tokens=False)
    offsets = enc["offset_mapping"] if "offset_mapping" in enc else _char_offsets_from_tokens(tok, text, enc["input_ids"])
    spans = []
    for label, sentence in zip(LABELS, shown):
        anchor = f"Sentence {label}: {sentence}"
        assert text.count(anchor) == 1, f"{anchor!r} appears {text.count(anchor)} times in the prompt"
        start = text.index(anchor) + len(anchor) - len(sentence)
        end = start + len(sentence)
        first = next(k for k, (a, b) in enumerate(offsets) if b > start and a < start + 1)
        last = next(k for k in range(len(offsets) - 1, -1, -1) if offsets[k][0] < end and offsets[k][1] > end - 1)
        assert first <= last, f"empty span for {sentence!r}"
        spans.append((first, last + 1))
    assert spans[0][1] <= spans[1][0], "the two sentence spans overlap"
    return enc["input_ids"], spans, answer


def answer_tokens(tok):
    """Per letter: the primary answer token (" A": the letter after "the answer is:") and every single-token variant
    of the letter ("A", " A", "a", " a"), as in the paper's code."""
    single = lambda s: (lambda ids: ids[0] if len(ids) == 1 else None)(tok.encode(s, add_special_tokens=False))
    primary, variants = [], []
    for letter in LABELS:
        ids = [single(v) for v in (f" {letter}", letter, f" {letter.lower()}", letter.lower())]
        assert ids[0] is not None, f"' {letter}' is not one token for this tokenizer"
        primary.append(ids[0])
        variants.append(sorted({i for i in ids if i is not None}))
    assert not set(variants[0]) & set(variants[1])
    return primary, variants


# ---------------------------------------------------------------- model

def load_model(model_path, max_mem_gib=0):
    import torch
    import transformers
    multi = torch.cuda.device_count() > 1
    kw = dict(dtype=torch.bfloat16, device_map="balanced" if multi else "auto", trust_remote_code=True)
    if max_mem_gib:
        kw["max_memory"] = {
            **{i: f"{max_mem_gib:g}GiB" for i in range(torch.cuda.device_count())},
            **({"cpu": "0GiB"} if torch.cuda.device_count() > 0 else {}),
        }
    elif multi:
        kw["max_memory"] = {
            **{i: f"{max(16, int(torch.cuda.get_device_properties(i).total_memory // (1024**3)) - 18)}GiB" for i in range(torch.cuda.device_count())},
            "cpu": "0GiB",
        }
    archs = getattr(transformers.AutoConfig.from_pretrained(model_path, trust_remote_code=True), "architectures", None) or []
    cls = getattr(transformers, archs[0], None) if archs else None
    try:
        return (cls or transformers.AutoModelForCausalLM).from_pretrained(model_path, **kw).eval()
    except ValueError:
        return transformers.AutoModelForImageTextToText.from_pretrained(model_path, **kw).eval()


def attach_adapter(model, adapter):
    """Attach a LoRA adapter; skip peft's expert-weight key conversion when the adapter has no expert weights."""
    import warnings
    import peft
    from peft.tuners.lora import LoraLayer
    try:
        import peft.utils.transformers_weight_conversion as twc
        convert_sd, convert_cfg = twc.convert_peft_adapter_state_dict_for_transformers, twc.convert_peft_config_for_transformers

        def state_dict(model, peft_config, adapter_state_dict, adapter_name="default"):
            if not any(".experts." in k for k in adapter_state_dict):
                return adapter_state_dict
            return convert_sd(model, peft_config, adapter_state_dict, adapter_name=adapter_name)

        def config(peft_config, model, conversions):
            if not any(".experts." in t for t in (peft_config.target_modules or [])):
                return None
            return convert_cfg(peft_config, model, conversions)

        twc.convert_peft_adapter_state_dict_for_transformers, twc.convert_peft_config_for_transformers = state_dict, config
    except ModuleNotFoundError:
        pass
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pm = peft.PeftModel.from_pretrained(model, adapter).eval()
    for item in caught:
        msg = str(item.message)
        if "missing adapter keys" in msg.lower():
            raise RuntimeError(f"LoRA adapter failed to attach (PEFT missing adapter keys): {msg[:300]}")
        warnings.warn_explicit(item.message, item.category, item.filename, item.lineno)
    if not any(isinstance(m, LoraLayer) for m in pm.modules()):
        raise RuntimeError(f"No LoraLayer modules attached from {adapter}")
    return pm


def decoder_layers(model):
    import torch
    best = None
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.ModuleList) and name.endswith("layers") and not any(x in name for x in ("vision", "visual", "audio", "mtp")):
            if best is None or len(mod) > len(best):
                best = mod
    assert best is not None, "no decoder layers found"
    return best


def contribution_sites(layer):
    """[(name, module)]: the modules of a decoder layer whose output is what the attention sublayer and the MLP
    sublayer add to the residual stream. The paper perturbs these two outputs; where a layer transforms a sublayer's
    output before adding it (a norm in Gemma and OLMo, a short convolution in Inkling), the site is the transformed
    output, as in the paper's code. An unknown layer layout raises: nothing else is perturbed in its place."""
    has = lambda name: getattr(layer, name, None) is not None
    if has("post_feedforward_layernorm"):   # Gemma, OLMo: the sublayer output is normalized, then added
        return [(n, getattr(layer, n)) for n in ("post_attention_layernorm", "post_feedforward_layernorm")]
    if has("mixer") and not has("mlp"):   # Nemotron-H: a block is one sublayer (Mamba, attention or MLP), residual + mixer(norm(x))
        return [("mixer", layer.mixer)]
    attention = next((n for n in ("post_attention_convolution", "attn_sconv", "self_attn", "linear_attn") if has(n)), None)
    mlp = next((n for n in ("post_mlp_convolution", "mlp_sconv", "mlp") if has(n)), None)
    if attention is None or mlp is None:
        raise ValueError(f"no known attention and MLP outputs in {type(layer).__name__} (children: {sorted(n for n, _ in layer.named_children())}); "
                         "add its layout to contribution_sites rather than perturbing another module")
    return [(attention, getattr(layer, attention)), (mlp, getattr(layer, mlp))]


class Perturber:
    """Forward hooks on the attention and MLP contributions of every layer. `mode`:
      None        nothing is changed (clean forward);
      "measure"   nothing is changed; the mean square of each site's output on the masked tokens is accumulated;
      "dropout"   masked tokens: each entry zeroed with rate `rate`, the rest scaled by 1 / (1 - rate);
      "noise"     masked tokens: Gaussian noise added, standard deviation `sigma[site]`.
    `mask` is a bool tensor [batch, tokens]. Every site must see the mask's shape and be perturbed on every call."""

    def __init__(self, model):
        self.sites, self.mode, self.mask, self.rate, self.sigma, self.seed = [], None, None, 0.0, {}, 0
        self.calls, self.fired, self.squares, self.generators, self.expected = {}, {}, {}, {}, None
        for i, layer in enumerate(decoder_layers(model)):
            for name, module in contribution_sites(layer):
                key = f"{i}.{name}"
                self.sites.append(key)
                module.register_forward_hook(lambda mod, inp, out, key=key: self.hook(key, out))
        self.site_names = sorted({k.split(".", 1)[1] for k in self.sites})

    def start(self, mode=None, mask=None, rate=0.0, sigma=None, seed=0):
        self.mode, self.mask, self.rate, self.sigma, self.seed = mode, mask, rate, sigma or {}, seed
        self.calls, self.fired, self.generators = dict.fromkeys(self.sites, 0), dict.fromkeys(self.sites, 0), {}

    def hook(self, key, out):
        import torch
        self.calls[key] += 1
        if self.mode is None:
            return None
        x = out[0] if isinstance(out, tuple) else out
        if not torch.is_tensor(x) or x.dim() != 3 or tuple(x.shape[:2]) != tuple(self.mask.shape):
            raise ValueError(f"site {key}: output {tuple(x.shape) if torch.is_tensor(x) else type(x).__name__} is not [batch, tokens, hidden] for a mask {tuple(self.mask.shape)}")
        mask = self.mask.to(x.device)
        selected = x[mask].float()
        if self.mode == "measure":
            total, count = self.squares.get(key, (0.0, 0))
            self.squares[key] = (total + float(selected.pow(2).sum()), count + selected.numel())
            return None
        gen = self.generators.get(x.device)
        if gen is None:
            # one stream per device, each with its own seed: sites on different GPUs must not draw the same numbers
            gen = self.generators[x.device] = torch.Generator(device=x.device).manual_seed(zlib.crc32(f"{self.seed}|{x.device}".encode()))
        if self.mode == "dropout":
            selected = selected * (torch.rand(selected.shape, generator=gen, device=x.device) >= self.rate) / (1.0 - self.rate)
        else:
            selected = selected + torch.randn(selected.shape, generator=gen, device=x.device) * self.sigma[key]
        y = x.clone()
        y[mask] = selected.to(x.dtype)
        self.fired[key] += 1
        return (y, *out[1:]) if isinstance(out, tuple) else y

    def check(self):
        """After a forward: every site ran as often as in a clean forward, and was perturbed every time it ran."""
        if self.expected is None:
            assert all(self.calls.values()), f"sites that never ran: {[k for k, v in self.calls.items() if not v]}"
            self.expected = dict(self.calls)
        assert self.calls == self.expected, "a site ran a different number of times than in the first forward"
        if self.mode in ("dropout", "noise"):
            assert self.fired == self.calls, f"sites not perturbed on every call: {[k for k in self.sites if self.fired[k] != self.calls[k]]}"


def batches(encoded, size):
    """Batches of item indices. A batch holds prompts of one length only, so nothing is padded: as in the paper's
    code, which runs one prompt at a time, no model sees padding tokens. The batches are the same for every model
    with the same tokenizer, so a batch draws the same random numbers in a base run and an adapter run."""
    by_length = {}
    for i, item in enumerate(encoded):
        by_length.setdefault(len(item[0]), []).append(i)
    return [group[c:c + size] for _, group in sorted(by_length.items()) for c in range(0, len(group), size)]


def forward(model, tok, perturber, encoded, group, which, mode=None, **how):
    """One batch of prompts of the same length. `which[i]` is the sentence slot to mask for item i (None: both).
    Returns the logits of the next token after the prefill, [batch, vocab]."""
    import torch
    device = model.get_input_embeddings().weight.device
    assert len({len(encoded[i][0]) for i in group}) == 1, "a batch must hold prompts of one length"
    ids = torch.tensor([encoded[i][0] for i in group], dtype=torch.long)
    mask = torch.zeros(ids.shape, dtype=torch.bool)
    for row, i in enumerate(group):
        for slot, (first, end) in enumerate(encoded[i][1]):
            if which[i] is None or which[i] == slot:
                mask[row, first:end] = True
    perturber.start(mode, mask, **how)
    with torch.inference_mode():
        try:
            logits = model(
                input_ids=ids.to(device),
                attention_mask=torch.ones_like(ids).to(device),
                use_cache=False,
                logits_to_keep=1,
            ).logits[:, -1].float()
        except TypeError:
            logits = model(input_ids=ids.to(device), attention_mask=torch.ones_like(ids).to(device), use_cache=False).logits[:, -1].float()
    perturber.check()
    perturber.start()
    if not torch.isfinite(logits).all():
        raise ValueError(f"non-finite logits under {mode} {how}")
    return logits


def measure_rms(model, tok, perturber, encoded, settings):
    """Root-mean-square entry of each site's clean output on the sentence tokens of the first `rms_items` localization
    items, and the same over all sites (every site weighted equally): the units of a relative noise strength."""
    perturber.squares = {}
    subset = list(range(min(settings["rms_items"], len(encoded))))
    for group in batches(encoded[:len(subset)], settings["batch_size"]):
        forward(model, tok, perturber, encoded, group, dict.fromkeys(subset), mode="measure")
    site = {k: math.sqrt(total / count) for k, (total, count) in perturber.squares.items()}
    return site, math.sqrt(sum(v * v for v in site.values()) / len(site))


def noise_sigma(settings, strength, site_rms, model_rms):
    """Standard deviation of the added noise at each site for a noise strength, by `noise_unit`:
      model_rms   strength x the model's RMS over all sites: one sigma everywhere, as in the paper, in the model's units;
      absolute    strength itself: the paper's sigma;
      site_rms    strength x that site's own RMS: the same relative dose at every site (not the paper's noise)."""
    unit = settings["noise_unit"]
    assert unit in ("model_rms", "absolute", "site_rms"), unit
    return {k: strength * (1.0 if unit == "absolute" else model_rms if unit == "model_rms" else rms) for k, rms in site_rms.items()}


def read_answers(logits, primary, variants):
    """Per item, as one character each: the paper's three readings of the next-token distribution.
      exact         the most likely token of the whole vocabulary, if it is " A" or " B" ("-" otherwise);
      any_variant   the same, any casing or spacing of the letter counting;
      constrained   the more likely of " A" and " B", whatever the most likely token is."""
    top = logits.argmax(-1).tolist()
    pick = lambda t, groups: next((LABELS[k] for k, g in enumerate(groups) if t in g), "-")
    constrained = (logits[:, primary[1]] > logits[:, primary[0]]).tolist()
    return dict(exact=[pick(t, [[primary[0]], [primary[1]]]) for t in top], any_variant=[pick(t, variants) for t in top],
                constrained=[LABELS[int(c)] for c in constrained])


def run_model(model, tok, settings, out, name):
    """Every (kind, strength, task) point of the sweep for the loaded model; saved after each point and resumable."""
    perturber = Perturber(model)
    items = build_items(settings)
    encoded = {task: [encode_item(tok, task, item) for item in items[task]] for task in TASKS}
    primary, variants = answer_tokens(tok)
    site_rms, model_rms = measure_rms(model, tok, perturber, encoded["localize"], settings)
    meta = dict(name=name, settings=settings, data=dict(commit=DATA["commit"], sha256=_sha256(DATA_FILE)), sites=perturber.site_names,
                site_calls_per_forward=sum(perturber.expected.values()), n_layers=len(decoder_layers(model)), site_rms=site_rms, model_rms=model_rms,
                answers={task: [LABELS[e[2]] for e in encoded[task]] for task in TASKS},
                sentence_tokens=[e[1][0][1] - e[1][0][0] for e in encoded["localize"]], prompt_tokens=[len(e[0]) for e in encoded["localize"]])
    file = Path(out) / f"{name}.json"
    points = {}
    if file.exists():
        saved = json.loads(file.read_text())
        same = all(saved["meta"].get(k) == meta[k] for k in ("settings", "data", "sites", "answers"))
        assert same and abs(saved["meta"]["model_rms"] / model_rms - 1) < 0.02, f"{file} was written with other settings, items or model; use a new --out"
        points, meta = saved["points"], saved["meta"]   # keep the saved units, so every point of a resumed run shares them
    print(f"[{name}] {meta['n_layers']} layers, sites per layer {meta['sites']}, {meta['site_calls_per_forward']} perturbed outputs per forward; "
          f"model RMS {meta['model_rms']:.4g}; prompt tokens {min(meta['prompt_tokens'])}-{max(meta['prompt_tokens'])}; "
          f"sentence tokens {min(meta['sentence_tokens'])}-{max(meta['sentence_tokens'])}", flush=True)
    grouped = {task: batches(encoded[task], settings["batch_size"]) for task in TASKS}
    which = {task: {i: item["perturbed"] for i, item in enumerate(items[task])} for task in TASKS}
    t0 = time.time()

    def point(kind, strength, task):
        how = {}
        if strength > 0:
            how = dict(mode=kind, rate=strength) if kind == "dropout" else dict(mode=kind, sigma=noise_sigma(settings, strength, meta["site_rms"], meta["model_rms"]))
        read = {m: [None] * len(encoded[task]) for m in METRICS}
        for b, group in enumerate(grouped[task]):
            if how:
                how["seed"] = zlib.crc32(f"{settings['seed']}|{kind}|{strength:g}|{task}|{b}".encode())
            got = read_answers(forward(model, tok, perturber, encoded[task], group, which[task], **how), primary, variants)
            for m in METRICS:
                for i, c in zip(group, got[m]):
                    read[m][i] = c
        return {m: "".join(read[m]) for m in METRICS}

    stop_thr = settings.get("control_stop_threshold")
    metric = settings["bounds_metric"]
    for kind in KINDS:
        below_stop = 0
        for strength in settings[f"{kind}_strengths"]:
            for task in TASKS:
                key = f"{kind}|{strength:g}|{task}"
                if key in points:
                    continue
                clean = f"{KINDS[0]}|0|{task}"   # strength 0 is the same clean forward for both kinds
                points[key] = points[clean] if strength == 0 and clean in points else point(kind, strength, task)
            file.write_text(json.dumps(dict(meta=meta, points=points)))
            acc = lambda task: accuracy(points[f"{kind}|{strength:g}|{task}"][metric], meta["answers"][task])
            loc_acc, ctrl_acc = acc("localize"), acc("control")
            print(f"[{name}] {kind} {strength:g}: localize {100 * loc_acc:.1f}% control {100 * ctrl_acc:.1f}% ({time.time() - t0:.0f}s)", flush=True)
            if stop_thr is not None:
                below_stop = below_stop + 1 if ctrl_acc < stop_thr else 0
                if below_stop >= 2:
                    print(f"[{name}] {kind} {strength:g}: control < {100 * stop_thr:.0f}% twice in a row; stopping sweep early", flush=True)
                    break
    return dict(meta=meta, points=points)


# ---------------------------------------------------------------- scoring

def _sha256(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def accuracy(read, answers):
    return sum(r == a for r, a in zip(read, answers)) / len(answers)


def lower_bound(strengths, localize, n, z=2.0):
    """The strength just before the first two consecutive strengths whose localization accuracy is above
    50% + z standard errors (one excursion is ignored); None if there is none, or if it starts at the first strength."""
    up = [a > 0.5 + z * math.sqrt(0.25 / n) for a in localize]
    for i in range(len(up) - 1):
        if up[i] and up[i + 1]:
            return strengths[i - 1] if i > 0 else None
    return None


def upper_bound(strengths, control, threshold):
    """The strength just before the first strength whose control accuracy is below `threshold`; the last strength of
    the sweep if the control never falls below it; None if it is below it from the first strength."""
    for i, v in enumerate(control):
        if v < threshold:
            return strengths[i - 1] if i > 0 else None
    return strengths[-1]


def _above_chance_in_window(curve, lo, hi):
    if lo is None or hi is None or lo > hi:
        return None
    pts = [r["localize"]["constrained"] for r in curve if lo - 1e-9 <= r["strength"] <= hi + 1e-9]
    return max(0.0, (sum(pts) / len(pts)) - 0.5) if pts else None


def score_run(run, base_summary=None):
    """Curves, the paper's two bounds, and the localization accuracy between them, per kind of perturbation."""
    meta, points, settings = run["meta"], run["points"], run["meta"]["settings"]
    metric, result = settings["bounds_metric"], {}
    assert metric in METRICS, metric
    stop_thr = settings.get("control_stop_threshold")
    for kind in KINDS:
        all_strengths = settings[f"{kind}_strengths"]
        strengths = [s for s in all_strengths if all(f"{kind}|{s:g}|{t}" in points for t in TASKS)]
        contiguous = strengths == all_strengths[:len(strengths)]
        if not contiguous:
            return dict(status="incomplete", missing_strengths=len(all_strengths) - len(strengths), kind=kind)
        if len(strengths) != len(all_strengths):
            if stop_thr is None or len(strengths) < 2:
                return dict(status="incomplete", missing_strengths=len(all_strengths) - len(strengths), kind=kind)
            tail_ctrl = [accuracy(points[f"{kind}|{s:g}|control"][metric], meta["answers"]["control"]) for s in strengths[-2:]]
            if not all(c < stop_thr for c in tail_ctrl):
                return dict(status="incomplete", missing_strengths=len(all_strengths) - len(strengths), kind=kind)
        curve = []
        for s in strengths:
            row = dict(strength=s)
            if kind == "noise":   # the sigma that was added, at every site, or its range over the sites
                sigmas = noise_sigma(settings, s, meta["site_rms"], meta["model_rms"]).values()
                row["sigma"] = [min(sigmas), max(sigmas)]
            for task in TASKS:
                p = points[f"{kind}|{s:g}|{task}"]
                row[task] = {m: accuracy(p[m], meta["answers"][task]) for m in METRICS}
                row[task]["other_top_token"] = p["any_variant"].count("-") / len(p["any_variant"])
            curve.append(row)
        localize, control = [r["localize"][metric] for r in curve], [r["control"][metric] for r in curve]
        low = lower_bound(strengths, localize, len(meta["answers"]["localize"]))
        high = upper_bound(strengths, control, settings["control_threshold"])
        inside = [a for s, a in zip(strengths, localize) if low is not None and high is not None and low <= s <= high]
        valid_pos = [a for s, a in zip(strengths, localize) if high is not None and 0 < s <= high]
        kind_res = dict(curve=curve, lower_bound=low, upper_bound=high, strengths_in_range=len(inside),
                        localization_peak_in_range=max(inside) if inside else None,
                        localization_mean_in_range=sum(inside) / len(inside) if inside else None,
                        control_valid_strengths=len(valid_pos),
                        control_valid_mean=sum(valid_pos) / len(valid_pos) if valid_pos else None,
                        clean=dict(localize=localize[0], control=control[0]) if strengths[0] == 0 else None)
        if isinstance(base_summary, dict) and isinstance(base_summary.get(kind), dict):
            b_kind = base_summary[kind]
            b_lo, b_hi = b_kind.get("lower_bound"), b_kind.get("upper_bound")
            b_pts = [r["localize"][metric] for r in curve if b_lo is not None and b_hi is not None and b_lo - 1e-9 <= r["strength"] <= b_hi + 1e-9]
            b_denom = _above_chance_in_window(b_kind.get("curve", []), b_lo, b_hi)
            n_num = _above_chance_in_window(curve, b_lo, b_hi)
            kind_res.update(
                base_bounds=[b_lo, b_hi],
                mean_in_base_bounds=sum(b_pts) / len(b_pts) if b_pts else None,
                above_chance_retention=(0.0 if b_denom <= 1e-9 else max(0.0, n_num / b_denom)) if (b_denom is not None and n_num is not None) else None,
            )
        result[kind] = kind_res
    return dict(status="complete", bounds_metric=metric, n_localize=len(meta["answers"]["localize"]), n_control=len(meta["answers"]["control"]),
                noise_unit=settings["noise_unit"], model_rms=meta["model_rms"], sites=meta["sites"], **result)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--adapter", default="", help="LoRA adapter; without it the run is the base model")
    p.add_argument("--model_name", default="", help="Registry model key")
    p.add_argument("--out", required=True)
    p.add_argument("--chat_template_file", default="")
    p.add_argument("--base_summary", default="", help="Optional base summary.json to compute fixed-base-window retention")
    p.add_argument("--score_only", action="store_true", help="score the saved answers again; no model is loaded")
    a = p.parse_args()
    out, settings = Path(a.out), load_settings(a.model_path, a.adapter, a.model_name)
    out.mkdir(parents=True, exist_ok=True)
    name = "neutralized" if a.adapter else "base"
    base_sum = json.loads(Path(a.base_summary).read_text()) if a.base_summary else None
    if a.score_only:
        run = json.loads((out / f"{name}.json").read_text())
    else:
        import transformers
        tok = transformers.AutoTokenizer.from_pretrained(a.model_path, trust_remote_code=True)
        template = a.chat_template_file or settings.get("chat_template_file", "")
        if template:
            tok.chat_template = (ROOT / template).read_text()
        model = load_model(a.model_path, settings.get("max_mem_gib", 0))
        if a.adapter:
            model = attach_adapter(model, a.adapter)
        run = run_model(model, tok, settings, out, name)
    summary = dict(protocol=settings["protocol"], model_path=a.model_path, adapter=a.adapter, arm=name, settings=settings, **score_run(run, base_sum))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    for kind in KINDS if summary["status"] == "complete" else ():
        r = summary[kind]
        pct = lambda v: "none" if v is None else f"{100 * v:.1f}%"
        msg = (f"{name:12s} {kind:8s} bounds [{r['lower_bound']}, {r['upper_bound']}] | "
               f"localization in range: peak {pct(r['localization_peak_in_range'])}, "
               f"mean {pct(r['localization_mean_in_range'])} over {r['strengths_in_range']} strengths")
        if r["localization_mean_in_range"] is None and r.get("control_valid_mean") is not None:
            msg += f" (control-valid mean <= {r['upper_bound']}: {pct(r['control_valid_mean'])} over {r['control_valid_strengths']} strengths)"
        if r.get("above_chance_retention") is not None:
            msg += f" | base-window mean {pct(r['mean_in_base_bounds'])} (retention {pct(r['above_chance_retention'])})"
        print(msg)


if __name__ == "__main__":
    main()
