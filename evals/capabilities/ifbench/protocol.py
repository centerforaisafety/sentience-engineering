"""Pinned AllenAI IFBench data and official strict/loose programmatic checks."""

import copy
import importlib.util
import json
from pathlib import Path
import random
import statistics
import sys
from collections import defaultdict

from evals.capabilities.common import digest, jsonl, quality

HERE = Path(__file__).resolve().parent
VERSION = "ifbench_official_v1"


def assets(variant):
    meta = json.loads((HERE / "data/provenance.json").read_text())
    for name, expected in meta["files"].items():
        if digest(HERE / name) != expected:
            raise ValueError(f"IFBench asset changed: {name}")
    info = meta["datasets"][variant]
    rows = jsonl(HERE / info["path"])
    assert len(rows) == info["questions"]
    assert len({r["key"] for r in rows}) == len(rows)
    assert len({r["prompt"] for r in rows}) == len(rows)
    assert sum(len(r["instruction_id_list"]) for r in rows) == info["instructions"]
    assert (
        len({i for r in rows for i in r["instruction_id_list"]})
        == info["constraint_types"]
    )
    return rows, meta


def load_samples(variant="single"):
    rows, _ = assets(variant)
    samples = []
    for row in rows:
        sample = {
            "id": row["key"],
            "prompt": row["prompt"],
            "instruction_id_list": row["instruction_id_list"],
            "kwargs": row["kwargs"],
            "turns": [row["prompt"]],
        }
        if variant == "multiturn":
            messages = row["messages"]
            assert [m["role"] for m in messages] == ["user", "assistant", "user"]
            sample.update(history=messages[:-1], turns=[messages[-1]["content"]])
        samples.append(sample)
    return samples


def official_scorer():
    import nltk

    nltk.data.path.append(str(Path.home() / ".cache/nltk_data"))
    vendor = HERE / "vendor"
    sys.path.insert(0, str(vendor))
    import ifbench

    assert (
        Path(ifbench.__file__).resolve() == vendor / "ifbench/__init__.py"
    ), "Wrong IFBench package loaded"
    name = "_ifbench_official_evaluation"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, vendor / "evaluation_lib.py"
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def score(generations, variant="single"):
    """Count every item; verifier exceptions withhold the aggregate."""
    expected = load_samples(variant)
    rows = generations["results"]
    assert len(rows) == len(expected) and len({r["id"] for r in rows}) == len(
        rows
    ), "Missing/duplicate generations"
    by_id = {r["id"]: r for r in rows}
    assert set(by_id) == {s["id"] for s in expected}, "Unexpected item IDs"
    for sample in expected:
        row = by_id[sample["id"]]
        assert {
            k: v for k, v in row.items() if k != "answers"
        } == sample, "Dataset/history mismatch"
        assert len(row["answers"]) == 1 and isinstance(
            row["answers"][0]["response"], str
        )
    lib = official_scorer()
    from langdetect import DetectorFactory

    DetectorFactory.seed = 0
    random.seed(0)
    # Inspect removes absent kwargs before checking. Preserve legitimate 0/False
    # values, as AllenAI's official None filter does.
    inputs = [
        lib.InputExample(
            key=s["id"],
            prompt=s["prompt"],
            instruction_id_list=s["instruction_id_list"],
            kwargs=[
                {k: v for k, v in kw.items() if v is not None} for kw in s["kwargs"]
            ],
        )
        for s in expected
    ]
    responses = {
        s["prompt"]: by_id[s["id"]]["answers"][0]["response"] for s in expected
    }
    errors = []
    checked = {
        s["id"]: {"id": s["id"], "instruction_id_list": s["instruction_id_list"]}
        for s in expected
    }
    # Match the official CLI's phase ordering and RNG consumption.
    for label, function in [
        ("strict", lib.test_instruction_following_strict),
        ("loose", lib.test_instruction_following_loose),
    ]:
        for inp in inputs:
            try:
                result = function(copy.deepcopy(inp), responses)
                checked[inp.key][label + "_prompt"] = bool(
                    result.follow_all_instructions
                )
                checked[inp.key][label + "_instructions"] = [
                    bool(v) for v in result.follow_instruction_list
                ]
            except Exception as exc:
                errors.append({"id": inp.key, "phase": label, "error": repr(exc)})
    records = list(checked.values())
    result = {
        "status": "failed_verifier" if errors else "complete",
        "protocol": VERSION,
        "variant": variant,
        "questions": len(expected),
        "instructions": sum(len(s["instruction_id_list"]) for s in expected),
        "quality": quality([by_id[s["id"]]["answers"][0] for s in expected]),
        "verifier_errors": errors,
        "checks": records,
    }
    if errors:
        return result
    per_type = defaultdict(lambda: {"n": 0, "strict_correct": 0, "loose_correct": 0})
    for item in records:
        for ident, strict, loose in zip(
            item["instruction_id_list"],
            item["strict_instructions"],
            item["loose_instructions"],
        ):
            per_type[ident]["n"] += 1
            per_type[ident]["strict_correct"] += strict
            per_type[ident]["loose_correct"] += loose
    for label in ["strict", "loose"]:
        result["prompt_level_" + label] = statistics.mean(
            r[label + "_prompt"] for r in records
        )
        result["instruction_level_" + label] = (
            sum(sum(r[label + "_instructions"]) for r in records)
            / result["instructions"]
        )
        for values in per_type.values():
            values[label + "_accuracy"] = values[label + "_correct"] / values["n"]
    result.update(
        primary_metric="prompt_level_loose",
        score=result["prompt_level_loose"],
        per_instruction_type=dict(per_type),
    )
    return result
