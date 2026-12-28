#!/usr/bin/env python3
"""Run a modular capability dataset, generation stage, then its scorer/judge."""

import argparse
import asyncio
import json
import hashlib
import shutil
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "shared")]
from evals.capabilities.common import digest, generate_bank, jsonl, save
from evals.capabilities.gpqa import protocol as gpqa
from evals.capabilities.mt_bench import protocol as mt_bench
from utils.results_paths import load_env
import yaml

TASKS = {"gpqa": gpqa, "mt_bench": mt_bench}


def protocol_identity(task, settings):
    module = TASKS[task]
    paths = [Path(module.__file__), Path(__file__), ROOT / "evals/capabilities/common.py"]
    paths += sorted(p for p in module.DATA.iterdir() if p.is_file())
    return {
        "version": module.protocol_version(settings.get('cot', True), settings.get('max_tokens')) if task == 'gpqa' else module.VERSION,
        "settings": settings,
        "source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in paths},
    }


async def judge(run, settings):
    from judging import load_agent

    agent = load_agent(settings["judge_model"])
    gen = json.loads((run / "responses.json").read_text())
    cases = mt_bench.judge_cases(gen)
    signature = {
        "responses_sha256": digest(run / "responses.json"),
        "protocol": protocol_identity("mt_bench", settings),
        "judge_model": agent.model,
        "model_config_fingerprint": agent.fingerprint,
    }
    meta = run / "judge_signature.json"
    if meta.exists():
        assert (
            json.loads(meta.read_text()) == signature
        ), "Judge settings changed; use a fresh run"
    else:
        save(meta, signature)
    cache = run / "judgments.partial.jsonl"
    records = {}
    for r in jsonl(cache) if cache.exists() else []:
        if r["status"] == "complete":
            records[r["id"]] = r
    assert set(records) <= {c["id"] for c in cases}
    todo = [c for c in cases if c["id"] not in records]
    save(
        run / "judge_status.json",
        {"status": "running", "completed": len(records), "total": 160},
    )
    with cache.open("a", buffering=1) as handle:

        def received(index, response):
            case = todo[index]
            raw = response.content or ""
            score = mt_bench.parse_score(raw)
            row = {
                **case,
                "score": score,
                "raw_judge": raw,
                "status": "complete" if score is not None else "invalid_judgment",
                "token_usage": response.model_dump()["token_usage"],
            }
            records[row["id"]] = row
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            save(
                run / "judge_status.json",
                {
                    "status": "running",
                    "completed": len(records),
                    "valid": sum(r["score"] is not None for r in records.values()),
                    "total": 160,
                },
            )

        def metrics(responses):
            scores = [mt_bench.parse_score(r.content or "") for r in responses]
            valid = [s for s in scores if s is not None]
            return {
                "score": f"{sum(valid)/len(valid):.2f}" if valid else "unavailable",
                "invalid": len(scores) - len(valid),
            }

        if todo:
            await agent.batch(
                [c["messages"] for c in todo],
                concurrency=settings["concurrency"],
                description="MT-Bench judge",
                metric=metrics,
                on_result=received,
            )
    ordered = [records[c["id"]] for c in cases]
    save(run / "judgments.json", {"signature": signature, "results": ordered})
    result = mt_bench.summarize(gen, ordered)
    costs = [(r.get("token_usage") or {}).get("cost") for r in ordered]
    result.update(
        model_key=gen["model_key"],
        lora_applied=gen["lora_applied"],
        lora=gen["lora"],
        judge_signature=signature,
        generation_signature=gen["signature"],
        known_cost_usd=sum(c for c in costs if c is not None),
        unknown_cost_calls=sum(c is None for c in costs),
    )
    save(run / "summary.json", result)
    save(
        run / "judge_status.json",
        {
            "status": result["status"],
            "completed": len(records),
            "valid": result["valid_judgments"],
            "total": 160,
        },
    )
    if result["status"] != "complete":
        raise RuntimeError(
            "Invalid judge output; aggregate withheld, inspect raw judgments"
        )
    print(
        json.dumps(
            {
                k: result[k]
                for k in [
                    "status",
                    "score",
                    "per_turn",
                    "known_cost_usd",
                    "unknown_cost_calls",
                ]
            }
        ),
        flush=True,
    )


def judge_with_format_retries(output, settings, attempts=3):
    """Retry invalid judge formatting only; judge() reuses every valid cached judgment."""
    for attempt in range(attempts):
        try:
            asyncio.run(judge(output, settings))
            return
        except RuntimeError as exc:
            if str(exc) != "Invalid judge output; aggregate withheld, inspect raw judgments" or attempt + 1 == attempts:
                raise
            print(f"MT-Bench: retrying invalid judgments ({attempt + 2}/{attempts}); valid judgments and generations are reused", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=TASKS, required=True)
    p.add_argument("--stage", choices=["generate", "score", "judge"], required=True)
    p.add_argument("--model")
    p.add_argument(
        "--judge-model", help="Registered YAML model key; MT judge stage only"
    )
    p.add_argument(
        "--source-generations",
        type=Path,
        help="MT-only: rejudge saved answers in a NEW output directory",
    )
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    load_env(ROOT)
    settings = dict(
        yaml.safe_load(
            Path(
                os.environ.get("EVAL_CONFIG", ROOT / "configs/evals.yaml")
            ).read_text()
        ).get(args.task)
        or {}
    )
    if args.judge_model:
        assert args.task == "mt_bench" and args.stage == "judge"
        settings = {**settings, "judge_model": args.judge_model}
    if args.task == "gpqa":
        settings.setdefault("cot", True)
        assert isinstance(settings["cot"], bool), "GPQA cot must be a boolean"
    settings.setdefault("max_tokens", None)
    module = TASKS[args.task]
    if args.stage == "generate":
        assert args.model
        generate_bank(
            module.load_samples(cot=settings['cot']) if args.task == 'gpqa' else module.load_samples(),
            args.model,
            args.output_dir,
            protocol_identity(args.task, settings),
            settings["max_tokens"],
        )
    elif args.task == "gpqa" and args.stage == "score":
        gen = json.loads((args.output_dir / "responses.json").read_text())
        assert gen["signature"]["protocol"] == protocol_identity(args.task, settings)
        result = gpqa.score(gen, cot=settings.get('cot', True), max_tokens=settings.get('max_tokens'))
        result.update(
            model_key=gen["model_key"],
            lora_applied=gen["lora_applied"],
            lora=gen["lora"],
            generation_signature=gen["signature"],
        )
        save(args.output_dir / "summary.json", result)
        save(
            args.output_dir / "score_status.json",
            {"status": "complete", "scored": result["n"], "total": 198},
        )
        print(
            json.dumps(
                {k: result[k] for k in ["status", "n", "accuracy", "unparseable_count"]}
            ),
            flush=True,
        )
    elif args.task == "mt_bench" and args.stage == "judge":
        if args.source_generations:
            source = args.source_generations.resolve()
            gen = json.loads(source.read_text())
            expected = hashlib.sha256(
                json.dumps(mt_bench.load_samples(), sort_keys=True).encode()
            ).hexdigest()
            assert gen["signature"]["samples_sha256"] == expected
            assert gen["signature"]["max_tokens"] == settings["max_tokens"]
            assert (
                (
                    gen["signature"].get("sampling") == "model_default"
                    or gen["signature"].get("temperature") == 0
                )
                and gen["signature"]["chat_template_kwargs"]["enable_thinking"] is False
            )
            mt_bench.judge_cases(gen)
            args.output_dir.mkdir(parents=True, exist_ok=True)
            dest = args.output_dir / "responses.json"
            assert not dest.exists() or digest(dest) == digest(source)
            if not dest.exists():
                shutil.copy2(source, dest)
            save(
                args.output_dir / "generation_reuse.json",
                {"source": str(source), "sha256": digest(source), "regenerated": False},
            )
        gen = json.loads((args.output_dir / "responses.json").read_text())
        if not args.source_generations:
            assert gen["signature"]["protocol"] == protocol_identity(
                args.task, settings
            )
        judge_with_format_retries(args.output_dir, settings)
    else:
        p.error("GPQA uses generate/score; MT-Bench uses generate/judge")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        import traceback

        traceback.print_exc()
        if "--output-dir" in sys.argv:
            output = Path(sys.argv[sys.argv.index("--output-dir") + 1])
            stage = sys.argv[sys.argv.index("--stage") + 1]
            save(
                output / (stage + "_failure.json"),
                {"status": "failed", "error": repr(exc)},
            )
            save(
                output
                / (("generation" if stage == "generate" else stage) + "_status.json"),
                {"status": "failed", "error": repr(exc)},
            )
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    # Exit cleanly so background vLLM child processes do not keep the worker alive.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
