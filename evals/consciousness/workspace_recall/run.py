"""Workspace Recall evaluation runner.

Run: python evals/run.py --model MODEL --eval workspace_recall
Uses one base-fitted J++ lens for base and adapter across the 20-80% workspace depth
band under the instructed `Answer:` chat readout.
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

from evals.consciousness.workspace import BAND_VERSION, base_lens, model_depth, resolve_lens_source  # noqa: E402
from evals.consciousness.workspace_recall.protocol import FILLER, USER_PREFIX, VERSION, depth_layers  # noqa: E402
from evals.consciousness.workspace_recall.score import score_pair, sha  # noqa: E402
from utils.chat_template import resolve_chat_template_path  # noqa: E402
from utils.model_utils import resolve_hf_file  # noqa: E402

EVAL = ROOT / "evals/consciousness/workspace_recall"


def settings_for(model: str, cfg: dict, settings: dict) -> dict:
    c = settings.get("workspace_recall", {})
    base = str(base_lens(model, cfg, c, "Workspace Recall"))
    result = {"base_lens": base}
    own = c.get("own_lenses", {}).get(model)
    if own:
        if not cfg.get("lora_path"):
            raise ValueError("An own-adapter lens requires an adapter model")
        if not own.get("adapter"):
            raise ValueError("own_lenses entry must specify adapter")
        own_base_resolved = str(resolve_lens_source(own["base"], name="Workspace Recall")) if own.get("base") else base
        own_adapter_resolved = str(resolve_lens_source(own["adapter"], name="Workspace Recall"))
        result.update(own_base_lens=own_base_resolved, own_adapter_lens=own_adapter_resolved)
    for p in result.values():
        if not Path(p).is_file():
            raise ValueError(f"Missing Workspace Recall lens: {p}")
    return result


def _capture(out: Path, cfg: dict, label: str, lens_name: str, lens_path: str, layers: list[int], adapter=None) -> None:
    out = Path(out)
    cmd = [
        sys.executable,
        "-u",
        str(EVAL / "capture.py"),
        "--model",
        str(cfg["path"]),
        "--label",
        label,
        "--out",
        str(out),
        "--data-dir",
        str(EVAL / "data/evaluations"),
        "--lens",
        f"{lens_name}={lens_path}",
        "--layer-set",
        "workspace=" + ",".join(map(str, layers)),
        "--filler",
        FILLER,
        "--user-prefix",
        USER_PREFIX,
    ]
    tpl = resolve_chat_template_path(cfg=cfg, model_path=cfg["path"])
    if tpl is not None:
        cmd += ["--chat-template", str(tpl)]
    if adapter:
        cmd += ["--adapter", str(adapter)]

    cfg_file = resolve_hf_file(cfg["path"], "config.json")
    identity = {
        "command": cmd,
        "worker_sha256": sha(EVAL / "capture.py"),
        "lens_sha256": sha(lens_path),
        "model_config_sha256": sha(cfg_file),
        "data_sha256": {p.name: sha(p) for p in sorted((EVAL / "data/evaluations").glob("*")) if p.is_file()},
        "template_sha256": sha(tpl) if tpl is not None else None,
        "adapter_sha256": (
            {p.name: sha(p) for p in sorted(Path(adapter).glob("*")) if p.is_file()} if adapter else None
        ),
    }
    receipt = out / "input_identity.json"
    if receipt.exists() and json.loads(receipt.read_text()) != identity:
        raise ValueError(f"Changed inputs at existing output: {out}; use a new output directory")
    out.mkdir(parents=True, exist_ok=True)
    receipt.write_text(json.dumps(identity, indent=2) + "\n")
    if (out / "summary.json").exists() and (out / "ranks.csv").exists():
        return
    subprocess.run(
        cmd,
        check=True,
        cwd=ROOT,
        env=dict(
            os.environ,
            PYTHONPATH=os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")]),
            TOKENIZERS_PARALLELISM="false",
        ),
    )


def generate(out: str | Path, model: str, cfg: dict, inputs: dict) -> None:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    n_layers = model_depth(cfg)
    layers = depth_layers(n_layers)
    _capture(out / "base", cfg, model + ":base", "base_lens", inputs["base_lens"], layers)
    adapter = cfg.get("lora_path")
    if adapter:
        _capture(out / "adapter", cfg, model, "base_lens", inputs["base_lens"], layers, adapter)

    comparisons = {
        "fixed_base": {
            "base": "base",
            "adapter": "adapter" if adapter else "base",
            "base_lens": "base_lens",
            "adapter_lens": "base_lens",
        }
    }
    if inputs.get("own_adapter_lens"):
        own_base = inputs.get("own_base_lens", inputs["base_lens"])
        reuse_base = sha(own_base) == sha(inputs["base_lens"])
        if not reuse_base:
            _capture(out / "own_base", cfg, model + ":base", "own_base_lens", own_base, layers)
        _capture(out / "own_adapter", cfg, model, "own_adapter_lens", inputs["own_adapter_lens"], layers, adapter)
        comparisons["own_fitted"] = {
            "base": "base" if reuse_base else "own_base",
            "adapter": "own_adapter",
            "base_lens": "base_lens" if reuse_base else "own_base_lens",
            "adapter_lens": "own_adapter_lens",
        }

    (out / "generation.json").write_text(
        json.dumps(
            {
                "version": VERSION,
                "model": model,
                "n_layers": n_layers,
                "layers": layers,
                "layer_band_protocol": BAND_VERSION,
                "comparisons": comparisons,
            },
            indent=2,
        )
        + "\n"
    )
    if adapter:
        a = json.loads((out / "adapter/summary.json").read_text())["adapter_attach"]
        (out / "adapter_probe.json").write_text(json.dumps({"lora_applied": True, **a}, indent=2) + "\n")


def score(out: str | Path) -> dict:
    out = Path(out)
    g = json.loads((out / "generation.json").read_text())
    if g["version"] != VERSION:
        raise ValueError("Workspace Recall protocol mismatch")
    results = {
        mode: score_pair(
            out / c["base"],
            out / c["adapter"],
            c["base_lens"],
            c["adapter_lens"],
            g["layers"],
            fixed_lens=mode == "fixed_base",
        )
        for mode, c in g["comparisons"].items()
    }
    result = {
        "version": VERSION,
        "status": "complete",
        "model": g["model"],
        "workspace_recall": results["fixed_base"],
        "comparisons": results,
    }
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    from utils.model_utils import get_model_config

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--own-lens", type=str)
    p.add_argument("--own-base-lens", type=str)
    p.add_argument("--base-lens", type=str)
    a = p.parse_args()
    cfg = get_model_config(a.model)
    config = yaml.safe_load(Path(os.environ.get("EVAL_CONFIG", ROOT / "configs/evals.yaml")).read_text())
    c = config.setdefault("workspace_recall", {})
    if a.base_lens:
        c.setdefault("base_lenses", {})[a.model] = str(a.base_lens)
    if a.own_lens:
        c.setdefault("own_lenses", {})[a.model] = {
            "adapter": str(a.own_lens),
            **({"base": str(a.own_base_lens)} if a.own_base_lens else {}),
        }
    elif a.own_base_lens:
        p.error("--own-base-lens requires --own-lens")
    inputs = settings_for(a.model, cfg, config)
    generate(a.out, a.model, cfg, inputs)
    print(json.dumps(score(a.out)["workspace_recall"], indent=2))
