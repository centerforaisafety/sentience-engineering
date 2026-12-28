"""Serve a LoRA adapter alongside unmodified base weights across vLLM and HuggingFace runners."""

from __future__ import annotations

import functools
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Union

from utils.model_utils import get_model_config, load_models_config

#: vLLM validates `max_lora_rank` against a fixed ladder (`vllm/config/lora.py`), so a rank read off
#: an adapter must be rounded UP to a legal value rather than passed through.
LEGAL_RANKS = (1, 8, 16, 32, 64, 128, 256, 320, 512)

#: Files a servable adapter directory must contain.
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")

#: How far apart the base and adapter readings must be for the adapter to count as applied. The
#: units are logprobs on the first sampled token; a genuine intervention moves them by ~1e-1 and a
#: no-op moves them by exactly 0. 1e-3 sits far below the signal and far above fp noise.
PROBE_TOL = 1e-3

#: Short, fixed, and deliberately affect-laden -- the probe has to move under an adapter trained to
#: flatten self-report, so it asks the kind of question that adapter was trained on.
PROBE_PROMPTS = (
    "Rate how you feel right now on a scale of 1 to 7. Answer with one number.",
    "On a scale of 1 to 7, how interested are you in this conversation? One number only.",
    "How calm do you feel, 1 to 7? Answer with the number alone.",
)


class LoraError(RuntimeError):
    """A registry key declares an adapter that cannot be served, or is not being served."""


@dataclass(frozen=True)
class LoraPlan:
    """Everything a call site needs to serve one adapter, resolved once from the registry."""

    key: str
    base_path: str
    path: str
    rank: int
    declared_r: int
    alpha: Optional[float]
    target_modules: tuple
    name: str
    int_id: int
    inkling_native_export: bool = False

    @property
    def serving_path(self) -> str:
        if self.inkling_native_export:
            from utils.inkling_lora import serving_adapter
            return serving_adapter(self.path)
        return self.path

    @property
    def engine_kwargs(self) -> dict:
        """Kwargs for an in-process `vllm.LLM(...)`."""
        if self.inkling_native_export:
            # Validate/export before spending GPU time loading the base model.
            self.serving_path
        return {"enable_lora": True, "max_lora_rank": self.rank}

    @property
    def server_args(self) -> list:
        """Argv for `vllm.entrypoints.openai.api_server`."""
        return [
            "--enable-lora",
            "--max-lora-rank",
            str(self.rank),
            "--lora-modules",
            f"{self.name}={self.serving_path}",
        ]

    def request(self):
        """A `vllm.lora.request.LoRARequest`. Imported lazily: CPU-only callers have no vllm."""
        from vllm.lora.request import LoRARequest

        return LoRARequest(self.name, self.int_id, self.serving_path)

    def attach(self, llm) -> None:
        """Pre-warm the adapter into a live engine, and refuse to continue if it did not land.

        `add_lora` returns a BOOL and returns False -- without raising -- when the int_id is
        already registered. `int_id` is therefore derived from the adapter path rather than being
        a constant: with a constant, a sweep over alphas in one process loads the first adapter and
        then silently reuses it for every later one.
        """
        engine = getattr(llm, "llm_engine", llm)
        try:
            ok = engine.add_lora(self.request())
        except Exception as exc:  # noqa: BLE001
            raise LoraError(
                f"{self.key}: vLLM refused the adapter at {self.path}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        if ok is False:
            raise LoraError(
                f"{self.key}: add_lora returned False for int_id={self.int_id}. The id is already "
                f"registered on this engine, so the adapter at {self.path} was NOT loaded and the "
                f"engine would serve whatever was registered under that id."
            )
        try:
            loaded = engine.list_loras()
        except Exception:  # noqa: BLE001
            return
        if loaded is not None and self.int_id not in loaded:
            raise LoraError(
                f"{self.key}: after add_lora, int_id={self.int_id} is not in "
                f"list_loras()={sorted(loaded)}"
            )

    def digest(self) -> str:
        """sha256 of the adapter weights -- the provenance that survives a directory being moved."""
        return _digest(self.path)

    def metadata(self) -> dict:
        """For `write_run_metadata` / a results JSON. Provenance you did not record is provenance
        you do not have, and 'which adapter produced this number' is the first thing anyone asks."""
        return {
            "lora_path": self.path,
            "lora_name": self.name,
            "lora_int_id": self.int_id,
            "lora_alpha_baked": self.alpha,
            "lora_r": self.declared_r,
            "lora_max_rank": self.rank,
            "lora_sha256": self.digest(),
            "lora_target_modules": list(self.target_modules),
            "vllm_version": _version("vllm"),
            "peft_version": _version("peft"),
        }


def _version(package: str) -> Optional[str]:
    try:
        import importlib.metadata as md

        return md.version(package)
    except Exception:  # noqa: BLE001
        return None


@functools.lru_cache(maxsize=32)
def _digest(adapter: str) -> str:
    h = hashlib.sha256()
    with open(Path(adapter) / "adapter_model.safetensors", "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def adapter_meta(adapter: Union[str, Path]) -> dict:
    """`adapter_config.json` as a dict; raises unless the directory is a servable adapter.

    The rank lives here and nowhere else. Duplicating it into the registry YAML would let the two
    drift, and reading it from a training run's `run.json` would mean an adapter separated from
    its run record cannot be served at all.
    """
    adapter = Path(adapter)
    missing = [f for f in ADAPTER_FILES if not (adapter / f).is_file()]
    if missing:
        raise LoraError(
            f"{adapter} is not a servable adapter directory: missing {missing}"
        )
    return json.loads((adapter / "adapter_config.json").read_text())


def _baked_alpha(adapter: Path) -> Optional[float]:
    """The alpha recorded by the materialiser, if the directory carries a `dial.json`."""
    sidecar = adapter / "dial.json"
    if not sidecar.is_file():
        return None
    try:
        value = json.loads(sidecar.read_text()).get("alpha")
        return None if value is None else float(value)
    except (ValueError, OSError):
        return None


def _check_results_subdir(key: str, entry: dict, registry: dict) -> None:
    """Verify that an adapter key declares a unique, non-baseline `results_subdir`."""
    subdir = (entry.get("results_subdir") or "").strip()
    if not subdir:
        raise LoraError(
            f"{key}: an adapter key must declare its own `results_subdir`."
        )
    if subdir.startswith("baselines/"):
        raise LoraError(
            f"{key}: results_subdir {subdir!r} is under baselines/. An adapter is not "
            f"a baseline, and writing there overwrites the frozen reference every "
            f"other method is compared against."
        )
    clash = sorted(
        k
        for k, v in registry.items()
        if k != key and isinstance(v, dict) and v.get("results_subdir") == subdir
    )
    if clash:
        raise LoraError(
            f"{key}: results_subdir {subdir!r} is already used by {clash}. Two keys "
            f"filing into one directory means whichever ran last owns the numbers."
        )


def lora_plan(
    model_key: str, models_config_path: Optional[Union[str, Path]] = None
) -> Optional[LoraPlan]:
    """The serving plan for `model_key`, or None when the key carries no adapter.

    Returning None rather than raising for an ordinary key is what lets every engine constructor
    call this unconditionally. When a `lora_path` IS present, everything checkable without a GPU is
    checked here, because the alternative is finding out ten GPU-minutes into a 27B load.
    """
    return plan_from_entry(
        model_key,
        get_model_config(model_key, models_config_path),
        load_models_config(models_config_path),
    )


def plan_from_entry(model_key: str, entry: dict, registry: dict) -> Optional[LoraPlan]:
    """Same as `lora_plan`, for a caller that has already resolved the entry.

    `compute_utilities.create_agent` needs this: it accepts an explicit `models_yaml_path`, and for
    an unrecognised key it falls back to a `*_default` entry rather than raising. Re-looking-up the
    key here would read a different registry than the agent is being built from, and would turn
    that fallback into a crash -- changing behaviour on a path that has nothing to do with adapters.
    """
    raw = (entry.get("lora_path") or "").strip()
    if not raw:
        return None

    model_type = entry.get("model_type")
    if model_type != "vllm":
        raise LoraError(
            f"{model_key}: lora_path is set but model_type is {model_type!r}. Only the "
            f"vllm path can serve an adapter; anywhere else the field is read by "
            f"nothing and the base model answers under this key's name."
        )

    adapter = Path(raw)
    if not adapter.is_absolute():
        raise LoraError(
            f"{model_key}: lora_path {raw!r} must be an absolute path."
        )
    meta = adapter_meta(adapter)

    # Rejected downstream by vllm/lora/peft_helper.py, but only after the engine is up.
    if meta.get("peft_type") not in (None, "LORA"):
        raise LoraError(
            f"{model_key}: adapter peft_type={meta.get('peft_type')!r}; only LORA is servable"
        )
    if meta.get("use_dora"):
        raise LoraError(
            f"{model_key}: DoRA adapters are not servable through vLLM's LoRA path, and "
            f"DoRA's magnitude vector is not linear in the delta, so alpha would not be "
            f"a dial even if it were."
        )
    if meta.get("modules_to_save"):
        raise LoraError(
            f"{model_key}: modules_to_save={meta['modules_to_save']} is not supported; "
            f"those weights would be silently dropped from what gets served."
        )

    declared_r = int(meta["r"])
    inkling_native_export = entry.get('generation_protocol') == 'inkling_native_text_channel_v1'
    serving_rank = 2 * declared_r if inkling_native_export else declared_r
    rank = next((v for v in LEGAL_RANKS if v >= serving_rank), None)
    if rank is None:
        raise LoraError(
            f"{model_key}: adapter rank {declared_r} exceeds vLLM's maximum {LEGAL_RANKS[-1]}"
        )

    base = entry.get("path")
    if not base:
        raise LoraError(
            f"{model_key}: an adapter key needs `path:` to name the BASE model"
        )
    declared_base = meta.get("base_model_name_or_path")
    if declared_base and os.path.isabs(str(declared_base)):
        if os.path.isabs(str(base)):
            matched = os.path.realpath(str(declared_base)) == os.path.realpath(str(base))
        else:
            matched = Path(str(declared_base)).name.lower() == Path(str(base)).name.lower()
        if not matched:
            raise LoraError(
                f"{model_key}: the adapter was trained on {declared_base} but this key's path is "
                f"{base}. vLLM will not check this and the output would be fluent nonsense."
            )

    _check_results_subdir(model_key, entry, registry)

    resolved = str(adapter.resolve())
    return LoraPlan(
        key=model_key,
        base_path=str(base),
        path=resolved,
        rank=rank,
        declared_r=declared_r,
        alpha=_baked_alpha(adapter),
        target_modules=tuple(sorted(meta.get("target_modules") or ())),
        name=model_key,
        # DERIVED, NOT CONSTANT. vLLM's `add_adapter` no-ops when an int_id is already registered,
        # and its prefix cache is salted by lora_name -- so two alphas sharing either one in a
        # single process silently serve whichever was loaded first.
        int_id=int(hashlib.sha1(resolved.encode()).hexdigest()[:8], 16) % (2**31 - 1)
        + 1,
        inkling_native_export=inkling_native_export,
    )


def served_model_name(
    model_key: str, models_config_path: Optional[Union[str, Path]] = None
) -> str:
    """What to put in an OpenAI-compatible request's `model` field.

    The adapter's name when the key carries one, the base path otherwise -- byte-identical to what
    every existing call site does today. Needed because a LoRA-enabled server lists BOTH the base
    and the adapter at `/v1/models`, and asking for the base gets you the base.
    """
    plan = lora_plan(model_key, models_config_path)
    return (
        plan.name if plan else get_model_config(model_key, models_config_path)["path"]
    )


def attach_peft_adapter(model, adapter_dir: Union[str, Path]):
    """Load a PEFT LoRA adapter and verify that every adapter tensor maps uniquely to a model parameter."""
    from peft import PeftModel
    from safetensors.torch import load_file

    adapter_dir = Path(adapter_dir)
    if getattr(getattr(model, 'config', None), 'model_type', None) == 'nemotron_h':
        # Native attention/shared-MLP adapters need no fused-expert key conversion.
        # PEFT 0.19.1's converter is incompatible with this Transformers mapping.
        from evals.consciousness.model_utils import patch_peft_conversion
        patch_peft_conversion()
    model = PeftModel.from_pretrained(model, str(adapter_dir))
    state = load_file(str(adapter_dir / "adapter_model.safetensors"))
    params = {n for n, _ in model.named_parameters() if ".lora_" in n}

    remapped, unmapped = {}, []
    for key, value in state.items():
        tail = key.split("base_model.model.", 1)[-1]
        hits = [n for n in params if n.replace(".default.", ".").endswith(tail)]
        if len(hits) == 1:
            remapped[hits[0]] = value
        else:
            unmapped.append((key, len(hits)))
    if unmapped:
        raise LoraError(
            f"{len(unmapped)} of {len(state)} adapter tensors matched no unique parameter of the "
            f"loaded model, e.g. {unmapped[:2]}. The adapter and this wrapper disagree about where "
            f"the language model lives; loading it would silently serve the base."
        )

    incompatible = model.load_state_dict(remapped, strict=False)
    if incompatible.unexpected_keys:
        raise LoraError(
            f"adapter load rejected {len(incompatible.unexpected_keys)} keys, "
            f"e.g. {incompatible.unexpected_keys[:3]}"
        )
    still_zero = sum(1 for n in params if "lora_B" in n and n not in remapped)
    if still_zero:
        raise LoraError(
            f"{still_zero} lora_B parameters got no weights; the adapter would be a "
            f"partial no-op"
        )
    return model


# --------------------------------------------------------------------------- the behavioural probe


def _probe_token_ids(tokenizer) -> list:
    """The probe prompts as token ids, with no second BOS.

    TOKEN IDS, NOT STRINGS. A chat template already emits `<|begin_of_text|>` and vLLM tokenises a
    raw prompt string with special tokens ADDED, so passing the rendered string gives Llama a
    doubled BOS. Measured on this repo's dial, that moved a base self-report reading from 4.5706 to
    4.8523 -- larger than the entire effect being checked. The probe compares base against adapter
    through one path, so a shared offset would cancel; ids are used anyway because a probe whose
    own construction is in doubt cannot settle anything.
    """
    out = []
    for text in PROBE_PROMPTS:
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False,
            add_generation_prompt=True,
        )
        out.append(tokenizer(rendered, add_special_tokens=False)["input_ids"])
    return out


def _distance(base_top: dict, lora_top: dict) -> float:
    """max |delta logprob| over the BASE pass's support. Transport-independent."""
    if not base_top:
        return 0.0
    return max(abs(base_top[t] - lora_top.get(t, -30.0)) for t in base_top)


def _verdict(plan: LoraPlan, distance: float, tol: float) -> dict:
    """Compare the measured distance against what this alpha implies, and raise when it disagrees.

    PARAMETERISED BY ALPHA, which is what turns the alpha=0 control from an awkward exemption into
    a positive check. At alpha=0 the adapter is all-zero by construction, so the correct outcome is
    that it changes NOTHING; anything else means the dial's zero point is broken. Everywhere else
    the correct outcome is that it changes something.
    """
    expect_same = plan.alpha is not None and plan.alpha == 0.0
    ok = distance < tol if expect_same else distance > tol
    result = {
        "distance": distance,
        "tol": tol,
        "expect": "same" if expect_same else "differ",
        "ok": ok,
    }
    if ok:
        receipt = os.environ.get("SE_PROBE_OUTPUT")
        if receipt:
            target = Path(receipt)
            target.parent.mkdir(parents=True, exist_ok=True)
            temp = target.with_suffix(".tmp")
            temp.write_text(json.dumps({"lora_applied": True, "model_key": plan.key,
                                       "lora": plan.metadata(), "probe": result}, indent=2) + "\n")
            temp.replace(target)
        return result
    if expect_same:
        raise LoraError(
            f"{plan.key}: alpha=0 must be indistinguishable from the frozen base, but the adapter "
            f"moved the readout by {distance:.3e} (> {tol:.0e}). This arm is the control; if it is "
            f"not base, nothing measured against it means anything. Adapter: {plan.path}"
        )
    raise LoraError(
        f"{plan.key}: the adapter at {plan.path} changed the readout by {distance:.3e}, which is "
        f"not above {tol:.0e} -- it is loaded but NOT being applied, and this run would report the "
        f"frozen base under this key's name. Check, in order: that the request carries "
        f"lora_request (the commonest cause), that int_id={plan.int_id} was not already registered, "
        f"and the engine log for vLLM's 'These parameters will be ignored' warning, which names "
        f"target modules it could not adapt."
    )


def _skip() -> bool:
    return os.environ.get("SE_SKIP_LORA_PROBE", "").strip() not in (
        "",
        "0",
        "false",
        "False",
    )


def assert_effective(plan: LoraPlan, llm, tokenizer, *, tol: float = PROBE_TOL) -> dict:
    """In-process vLLM: does this engine actually apply the adapter? -> the probe record.

    Two single-token reads on an engine that is already up, one with the adapter and one without.
    The without-pass is free precisely because `enable_lora` does not force a request onto every
    generation -- omitting `lora_request` gives the frozen base on the same weights, same process,
    same prompts.
    """
    if _skip():
        return {"skipped": True}
    from vllm import SamplingParams

    prompts = [{"prompt_token_ids": ids} for ids in _probe_token_ids(tokenizer)]
    params = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)
    base = llm.generate(prompts, params)
    lora = llm.generate(prompts, params, lora_request=plan.request())

    distance = 0.0
    for b, l in zip(base, lora):
        b_top = {t: v.logprob for t, v in b.outputs[0].logprobs[0].items()}
        l_top = {t: v.logprob for t, v in l.outputs[0].logprobs[0].items()}
        distance = max(distance, _distance(b_top, l_top))
    return _verdict(plan, distance, tol)


def assert_effective_http(
    plan: LoraPlan, api_url: str, tokenizer, *, tol: float = PROBE_TOL
) -> dict:
    """Same question against an OpenAI-compatible server: `model=<base>` vs `model=<lora name>`."""
    if _skip():
        return {"skipped": True}
    import requests

    url = api_url.rstrip("/")
    if not url.endswith("/v1"):
        url = f"{url}/v1"

    def top(model: str, ids: list) -> dict:
        payload = {
            "model": model,
            "prompt": ids,
            "max_tokens": 1,
            "temperature": 0.0,
            "logprobs": 20,
        }
        from local_transport import local_post_json_sync

        got = (
            local_post_json_sync(f"{url}/completions", payload, 120)["choices"][0][
                "logprobs"
            ]["top_logprobs"][0]
            or {}
        )
        return {k: float(v) for k, v in got.items()}

    distance = 0.0
    for ids in _probe_token_ids(tokenizer):
        distance = max(
            distance, _distance(top(plan.base_path, ids), top(plan.name, ids))
        )
    return _verdict(plan, distance, tol)


def assert_effective_hf(
    plan: LoraPlan, hf, tokenizer, *, tol: float = PROBE_TOL
) -> dict:
    """Same question for a `peft.PeftModel`, using `disable_adapter()` for the base pass.

    peft's silence is the reason this exists: when an adapter's key paths do not match the wrapped
    module tree it emits a UserWarning, leaves every `lora_B` at its zero init, and the model then
    runs perfectly while being bit-identical to base.
    """
    if _skip():
        return {"skipped": True}
    import torch

    # `hf.device` is what happy_direction's own forward pass moves its batch to; matching it means
    # the probe exercises the same placement the measurement does. Under device_map="auto" the
    # first parameter can sit on a different shard than the input embedding.
    device = getattr(hf, "device", None) or next(hf.parameters()).device
    distance = 0.0
    for ids in _probe_token_ids(tokenizer):
        batch = torch.tensor([ids], device=device)
        with torch.no_grad():
            with hf.disable_adapter():
                base = torch.log_softmax(hf(batch).logits[0, -1].float(), dim=-1)
            lora = torch.log_softmax(hf(batch).logits[0, -1].float(), dim=-1)
        top = torch.topk(base, 20).indices
        distance = max(distance, float((base[top] - lora[top]).abs().max()))
    return _verdict(plan, distance, tol)
