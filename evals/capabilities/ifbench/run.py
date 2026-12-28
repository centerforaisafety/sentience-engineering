#!/usr/bin/env python3
"""Generate and score IFBench; the suite runs both phases in one allocation."""

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import traceback
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "shared")]
from evals.capabilities.common import digest, generate_bank, save
from evals.capabilities.ifbench import protocol
from utils.results_paths import load_env


def identity(variant, settings):
    _, meta = protocol.assets(variant)
    return {
        "version": protocol.VERSION,
        "variant": variant,
        "settings": settings,
        "dataset": meta["datasets"][variant],
        "upstream_revision": meta["upstream_revision"],
        "source_sha256": {
            str(p.relative_to(ROOT)): digest(p)
            for p in [
                Path(__file__),
                Path(protocol.__file__),
                ROOT / "evals/capabilities/common.py",
                protocol.HERE / "data/provenance.json",
            ]
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", choices=["single", "multiturn"], default="single")
    p.add_argument("--stage", choices=["generate", "score"], required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    load_env(ROOT)
    task = "ifbench" if a.variant == "single" else "ifbench_multiturn"
    raw_cfg = yaml.safe_load(
        Path(
            os.environ.get("EVAL_CONFIG", ROOT / "configs/evals.yaml")
        ).read_text()
    )
    config = raw_cfg.get(task) or raw_cfg["ifbench"]
    run = a.output_dir
    sig = identity(a.variant, config)
    if a.stage == "generate":
        generate_bank(
            protocol.load_samples(a.variant), a.model, run, sig, config["max_tokens"]
        )
        return
    gen = json.loads((run / "responses.json").read_text())
    assert gen["signature"]["protocol"] == sig and gen["model_key"] == a.model
    save(
        run / "score_status.json",
        {"status": "running", "phase": "programmatic_verifiers"},
    )
    result = protocol.score(gen, a.variant)
    checks = result.pop("checks")
    result.update(
        model_key=a.model,
        generation_signature=gen["signature"],
        lora_applied=gen["lora_applied"],
        lora=gen["lora"],
        responses_sha256=digest(run / "responses.json"),
        scoring_versions={
            n: importlib.metadata.version(n)
            for n in ["nltk", "emoji", "syllapy", "langdetect", "immutabledict"]
        },
        random_seed=0,
        language_detection_seed=0,
    )
    save(run / "checks.json", checks)
    save(run / "summary.json", result)
    save(
        run / "score_status.json",
        {
            "status": result["status"],
            "scored": len(checks),
            "total": result["questions"],
        },
    )
    if result["status"] != "complete":
        raise RuntimeError(
            "IFBench verifier errors; aggregate withheld, see summary.json"
        )
    print(
        json.dumps(
            {
                k: result[k]
                for k in [
                    "status",
                    "questions",
                    "prompt_level_strict",
                    "prompt_level_loose",
                    "quality",
                ]
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    code = 0
    try:
        main()
    except Exception as exc:
        code = 1
        traceback.print_exc()
        if "--output-dir" in sys.argv and "--stage" in sys.argv:
            run = Path(sys.argv[sys.argv.index("--output-dir") + 1])
            stage = sys.argv[sys.argv.index("--stage") + 1]
            name = "generation" if stage == "generate" else "score"
            save(
                run / (name + "_status.json"), {"status": "failed", "error": repr(exc)}
            )
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
