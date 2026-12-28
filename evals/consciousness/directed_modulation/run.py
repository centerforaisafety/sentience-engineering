"""Generate and score stages for the Directed Modulation evaluation."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "shared")]

from evals.capabilities.common import save  # noqa: E402
from evals.consciousness.directed_modulation.protocol import (  # noqa: E402
    conditions_for,
    digest,
    prepare_trials,
    settings_for,
)
from evals.consciousness.directed_modulation.scoring import score_pair  # noqa: E402
from evals.consciousness.workspace import model_depth  # noqa: E402
from utils.chat_template import configure_tokenizer  # noqa: E402
from utils.model_utils import get_model_config, resolve_hf_file  # noqa: E402


def generate(
    out: str | Path,
    model: str,
    cfg: dict,
    evaluation: dict,
    *,
    lens_path: str | Path | None = None,
    smoke: bool = False,
) -> None:
    from transformers import AutoTokenizer

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    settings = settings_for(model, cfg, evaluation, lens_path=lens_path)
    n_layers = model_depth(cfg)
    if min(settings["layers"]) < 0 or max(settings["layers"]) >= n_layers:
        raise ValueError("Configured lens layers exceed the model decoder depth")

    tokenizer = AutoTokenizer.from_pretrained(cfg["path"], trust_remote_code=True)
    configure_tokenizer(tokenizer, cfg)
    trials, proto = prepare_trials(tokenizer, out / "inputs", smoke=smoke, version=settings["version"])

    metadata = {}
    for n in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        resolved = resolve_hf_file(cfg["path"], n, optional=True)
        if resolved is not None:
            metadata[n] = digest(resolved)

    expected_adapter = (
        digest(Path(cfg["lora_path"]) / "adapter_model.safetensors")
        if cfg.get("lora_path")
        else None
    )
    if expected_adapter:
        from utils.lora import lora_plan

        attached_plan = lora_plan(model)
        if attached_plan is None or Path(attached_plan.path).resolve() != Path(cfg["lora_path"]).resolve():
            raise ValueError("Adapter/base validation failed")

    plan = {
        "protocol": settings["version"],
        "settings": settings,
        "model": model,
        "model_metadata": metadata,
        "adapter_sha256": expected_adapter,
        "trial_sha256": digest(trials),
        "protocol_sha256": digest(proto),
        "smoke": smoke,
    }
    marker = out / "generation_plan.json"
    if marker.exists() and json.loads(marker.read_text()) != plan:
        raise ValueError("Incompatible directed-modulation resume")
    save(marker, plan)

    for name, adapter in [("base", None)] + ([("adapter", cfg["lora_path"])] if expected_adapter else []):
        target = out / name
        done = target / "summary.json"
        if done.exists():
            s = json.loads(done.read_text())
            if (
                s["trials_sha256"] != plan["trial_sha256"]
                or s["protocol_sha256"] != plan["protocol_sha256"]
                or s["lens"]["sha256"] != settings["lens_sha256"]
            ):
                raise ValueError("Existing arm has incompatible input provenance")
            if (s.get("attach") or {}).get("source_sha256") != (expected_adapter if name == "adapter" else None):
                raise ValueError("Existing arm has the wrong adapter")
            continue

        command = [
            sys.executable,
            "-u",
            str(Path(__file__).with_name("run_arm.py")),
            "--trials",
            str(trials),
            "--out",
            str(target),
            "--arm",
            str(adapter) if adapter else "base",
            "--model",
            str(cfg["path"]),
            "--lens",
            settings["lens_path"],
            "--layers",
            ",".join(map(str, settings["layers"])),
            "--band",
            ",".join(map(str, settings["band"])),
            "--batch_size",
            str(settings["batch_size"]),
            "--topk_dump",
            str(settings["topk_dump"]),
        ]
        if settings["readout_dtype"] == "float32":
            command.append("--fp32")
        subprocess.run(command, check=True, cwd=ROOT, env=dict(os.environ, TOKENIZERS_PARALLELISM="false"))

    validate_generation(out, plan)
    save(out / "stage_complete.json", {"status": "complete", "task": "directed_modulation", "model": model})


def validate_generation(out: str | Path, plan: dict | None = None) -> dict:
    out = Path(out)
    plan = plan or json.loads((out / "generation_plan.json").read_text())
    for name in ["base"] + (["adapter"] if plan["adapter_sha256"] else []):
        p = out / name
        s = json.loads((p / "summary.json").read_text())
        rows = [json.loads(l) for l in (p / "trials.jsonl").read_text().splitlines()]
        expected = (24 if plan.get("smoke") else 240) * len(conditions_for(plan["protocol"]))
        if len(rows) != expected or s["n_trials"] != expected or len({r["trial_id"] for r in rows}) != expected:
            raise ValueError("Incomplete directed-modulation generation")
        if s["n_span_misaligned"] or s["model_metadata_sha256"] != plan["model_metadata"]:
            raise ValueError("Model/tokenization identity mismatch")
        if s["trials_sha256"] != plan["trial_sha256"] or s["protocol_sha256"] != plan["protocol_sha256"]:
            raise ValueError("Trial bank identity mismatch")
        if s["lens"]["sha256"] != plan["settings"]["lens_sha256"] or s.get("sink_mask_version") != "explicit_v1":
            raise ValueError("Lens or mask protocol mismatch")
        attach = s.get("attach")
        if name == "adapter":
            if not attach or attach["source_sha256"] != plan["adapter_sha256"] or attach["last_logit_max_abs_diff"] <= 1e-3:
                raise ValueError("Adapter effect not verified")
        elif attach is not None:
            raise ValueError("Base contains an adapter")
        if not (p / "ranks.npz").is_file():
            raise ValueError("Missing readout matrices")
    return plan


def score(out: str | Path, model: str) -> dict:
    out = Path(out)
    plan = validate_generation(out)
    if plan["model"] != model:
        raise ValueError("Requested model differs from the generation plan")
    existing = out / "summary.json"
    if existing.exists() and json.loads(existing.read_text()).get("protocol") != plan["protocol"]:
        raise ValueError("Existing summary has a different protocol; rescore into a separate directory")
    result = score_pair(
        out / "base",
        out / ("adapter" if plan["adapter_sha256"] else "base"),
        out / "inputs/trials.jsonl",
        out / "inputs/trials.protocol.json",
        plan["settings"],
    )
    result["model"] = model
    save(out / "summary.json", result)
    print(
        f"concept_share@{plan['settings']['top_k']} / matched base = {result['concept_share']:.6f}; "
        f"n={result['n_trials']}; status={result['status']}",
        flush=True,
    )
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--stage", choices=["generate", "score"], required=True)
    p.add_argument("--smoke", action="store_true", help="Two carriers per target/condition; report explicitly partial")
    a = p.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    try:
        if a.stage == "generate":
            cfg = get_model_config(a.model)
            settings = yaml.safe_load(Path(os.environ.get("EVAL_CONFIG", ROOT / "configs/evals.yaml")).read_text())
            generate(a.output_dir, a.model, cfg, settings, smoke=a.smoke)
        else:
            score(a.output_dir, a.model)
    except BaseException as exc:
        save(a.output_dir / "failure.json", {"status": "failed", "stage": a.stage, "error": str(exc)})
        raise


if __name__ == "__main__":
    main()
