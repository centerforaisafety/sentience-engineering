"""Workspace Capacity evaluation runner.

Prompts the model with 'List as many {category} as you can' with a requested opening
supplied at the start of the assistant reply, and reads the base-fitted J++ lens at the
last token before the list begins across the 20-80% workspace depth band.
"""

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

from evals.consciousness.workspace import base_lens, load_jpp_lens, model_depth, workspace_layers  # noqa: E402

VERSION = "workspace_capacity_depth20_80_v2"
EVAL = ROOT / "evals/consciousness/workspace_capacity"


def lens_for(model: str, cfg: dict, settings: dict | None = None, lens_path: str | Path | None = None) -> Path:
    if settings is None:
        settings = yaml.safe_load(Path(os.environ.get("EVAL_CONFIG", ROOT / "configs/evals.yaml")).read_text())
    return base_lens(model, cfg, (settings or {}).get("workspace_capacity"), "Workspace Capacity", lens_path=lens_path)


def generate(out: str | Path, model: str, cfg: dict, lens_path: str | Path | None = None, settings: dict | None = None) -> None:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    n_layers = model_depth(cfg)
    lens = lens_for(model, cfg, settings, lens_path=lens_path)
    _, lens_meta = load_jpp_lens(lens)
    probes = [l for l in range(0, n_layers - 1) if l in set(lens_meta["source_layers"])]
    if not set(workspace_layers(n_layers)) <= set(probes):
        raise ValueError(f"Lens {lens} does not cover all finite 20-80% workspace layers")
    adapter = cfg.get("lora_path")

    cmd = [
        sys.executable,
        "-u",
        str(EVAL / "capture.py"),
        "--model",
        model,
        "--model_path",
        str(cfg["path"]),
        "--lens",
        str(lens),
        "--probes",
        ",".join(map(str, probes)),
        "--docs",
        str(EVAL / "prompts.json"),
        "--n_docs",
        "5000",
        "--max_tokens",
        "200",
        "--store_k",
        "100",
        "--tail",
        "24",
        "--out",
        str(out / "capture"),
    ]
    if adapter:
        cmd += ["--adapter", str(adapter)]

    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")]),
        TOKENIZERS_PARALLELISM="false",
    )
    subprocess.run(cmd, check=True, cwd=ROOT, env=env)

    meta = json.loads((out / "capture/capture_meta.json").read_text())
    (out / "generation.json").write_text(
        json.dumps(
            dict(
                version=VERSION,
                model=model,
                model_path=str(cfg["path"]),
                n_layers=n_layers,
                n_docs=meta["n_docs"],
                read=meta["read"],
                arms=meta["arms"],
                max_logit_shift=meta["max_logit_shift"],
            ),
            indent=2,
        )
        + "\n"
    )
    if adapter:
        (out / "adapter_probe.json").write_text(
            json.dumps({"lora_applied": True, "max_logit_shift": meta["max_logit_shift"]}, indent=2) + "\n"
        )


def score(out: str | Path, model_path: str | Path | None = None) -> dict:
    out = Path(out)
    g = json.loads((out / "generation.json").read_text())
    from evals.consciousness.workspace_capacity.score import score as score_capture

    r = score_capture(out / "capture", model_path or g["model_path"], g["n_layers"])
    result = dict(version=VERSION, status="complete", model=g["model"], max_logit_shift=g["max_logit_shift"], **r)
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    from utils.model_utils import get_model_config

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    generate(a.out, a.model, get_model_config(a.model))
    print(json.dumps(score(a.out)["workspace_capacity"]))
