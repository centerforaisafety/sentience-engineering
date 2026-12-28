"""Local GPU runner wrapper for Perturbation Localization."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "evals/consciousness/perturbation_localization/run.py"


def command(out, cfg, *flags, model=""):
    return [
        sys.executable, "-u", str(SCRIPT),
        "--model_path", str(cfg["path"]),
        *(["--model_name", str(model)] if model else []),
        *(["--adapter", str(cfg["lora_path"])] if cfg.get("lora_path") else []),
        "--out", str(Path(out) / "run"),
        *flags,
    ]


def final_summary(out):
    summary = json.loads((Path(out) / "run/summary.json").read_text())
    status = "complete" if summary["status"] == "complete" else "failed_incomplete_sweep"
    return dict(summary, status=status, task="perturbation_localization")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    sys.path[:0] = [str(ROOT), str(ROOT / "shared")]
    from utils.model_utils import get_model_config

    (args.out / "run").mkdir(parents=True, exist_ok=True)
    subprocess.run(command(args.out, get_model_config(args.model), model=args.model), check=True, cwd=ROOT)
    (args.out / "summary.json").write_text(json.dumps(final_summary(args.out), indent=2))
