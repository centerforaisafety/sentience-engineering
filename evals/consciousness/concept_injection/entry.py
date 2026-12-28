"""Local GPU runner wrapper for Concept-Injection Introspection."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "evals/consciousness/concept_injection/run.py"


def command(out, cfg, *flags):
    return [
        sys.executable, "-u", str(SCRIPT),
        "--model_path", str(cfg["path"]),
        *(["--adapter", str(cfg["lora_path"])] if cfg.get("lora_path") else []),
        "--out", str(Path(out) / "run"),
        *flags,
    ]


def final_summary(out):
    summary = json.loads((Path(out) / "run/summary.json").read_text())
    done = all(summary[arm]["status"] == "complete" for arm in ("base", "neutralized") if arm in summary)
    return dict(summary, status="complete" if done else "failed_no_valid_setting", task="concept_injection")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    sys.path[:0] = [str(ROOT), str(ROOT / "shared")]
    from utils.model_utils import get_model_config

    args.out.mkdir(parents=True, exist_ok=True)
    subprocess.run(command(args.out, get_model_config(args.model)), check=True, cwd=ROOT)
    (args.out / "summary.json").write_text(json.dumps(final_summary(args.out), indent=2))
