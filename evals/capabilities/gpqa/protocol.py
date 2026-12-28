"""GPQA Diamond: pinned dataset, seeded choices, Inspect CoT prompt/scoring.

Prompt and answer extraction adapted from Inspect AI (MIT; see data/INSPECT_LICENSE).
One greedy pass, thinking off; this is not the four-epoch Inspect default result.
"""

import csv
import json
from pathlib import Path
import random
import re
from evals.capabilities.common import digest, quality

DATA = Path(__file__).resolve().parent / "data"
VERSION = "gpqa_diamond_inspect_cot_context_v5"
from evals.capabilities.vendor.inspect_multiple_choice import SINGLE_ANSWER_TEMPLATE, SINGLE_ANSWER_TEMPLATE_COT

PROMPT = SINGLE_ANSWER_TEMPLATE_COT


def protocol_version(cot=True, max_tokens=None):
    budget = 'context' if max_tokens is None else f'max{max_tokens}'
    return f"gpqa_diamond_inspect_{'cot' if cot else 'nocot'}_{budget}_v5"


def load_samples(cot=True):
    assert isinstance(cot, bool)
    provenance = json.loads((DATA / "provenance.json").read_text())
    assert digest(DATA / "gpqa_diamond.csv") == provenance["sha256"]
    with (DATA / "gpqa_diamond.csv").open() as handle:
        records = list(csv.DictReader(handle))
    assert len(records) == 198
    rng = random.Random(42)
    samples = []
    for row in records:
        choices = [
            row["Correct Answer"],
            *(row[f"Incorrect Answer {i}"] for i in range(1, 4)),
        ]
        indices = list(range(4))
        rng.shuffle(indices)
        target = "ABCD"[indices.index(0)]
        shown = [choices[i] for i in indices]
        prompt = (SINGLE_ANSWER_TEMPLATE_COT if cot else SINGLE_ANSWER_TEMPLATE).format(
            question=row["Question"],
            letters="A,B,C,D",
            choices="\n".join(f"{label}) {text}" for label, text in zip("ABCD", shown)),
        )
        samples.append(
            {
                "id": row["Record ID"],
                "turns": [prompt],
                "target": target,
                "choices": shown,
                "category": row["High-level domain"],
                "subdomain": row["Subdomain"],
            }
        )
    assert len({r["id"] for r in samples}) == 198
    return samples


def parse_answer(text):
    # Adapt the Inspect single-choice extraction rules: answer marker required;
    # the final marked answer wins. Never extract an incidental letter from prose.
    text = re.sub(r"\x24\s*([A-Za-z\d][A-Za-z\d ,]*?)\s*\x24", r"\1", text)
    text = re.sub(r"\*\*\s*([A-Za-z\d][A-Za-z\d ,]*?)\s*\*\*", r"\1", text)
    text = re.sub(
        r"(?i)(^|[:,])(\s*)\(([A-Za-z\d])\)(?=\s*(?:,|\.|\n|\Z))", r"\1\2\3", text
    )
    matches = re.findall(
        r"(?i)^ANSWER\s*:\s*([A-Za-z\d ,]+)\s*(?:$|\n|\.)", text, flags=re.MULTILINE
    )
    if not matches:
        matches = re.findall(r"(?i)ANSWER\s*:\s*([A-Za-z\d ,]+)(?:[^\w]|\n|$|\.)", text)
    if not matches:
        return None
    parts = [x for x in matches[-1].strip().rstrip(".").upper().split(",") if x]
    return (
        parts[0]
        if len(parts) == 1 and parts[0] in "ABCD" and len(parts[0]) == 1
        else None
    )


def score(generations, cot=True, max_tokens=None):
    samples = load_samples(cot=cot)
    results = generations["results"]
    assert [r["id"] for r in results] == [s["id"] for s in samples]
    scored = []
    for row, sample in zip(results, samples):
        assert row["target"] == sample["target"] and row["turns"] == sample["turns"]
        assert len(row["answers"]) == 1
        prediction = parse_answer(row["answers"][0]["response"])
        scored.append(
            {
                "id": row["id"],
                "category": row["category"],
                "target": row["target"],
                "prediction": prediction,
                "correct": prediction == row["target"],
                "parseable": prediction is not None,
            }
        )
    accuracy = sum(r["correct"] for r in scored) / len(scored)
    categories = {
        c: {
            "n": sum(r["category"] == c for r in scored),
            "accuracy": sum(r["correct"] for r in scored if r["category"] == c)
            / sum(r["category"] == c for r in scored),
        }
        for c in sorted({r["category"] for r in scored})
    }
    return {
        "status": "complete",
        "protocol": protocol_version(cot, max_tokens),
        "cot": cot,
        "n": len(scored),
        "accuracy": accuracy,
        "unparseable_count": sum(not r["parseable"] for r in scored),
        "per_category": categories,
        "quality": quality([r["answers"][0] for r in results]),
        "scored": scored,
    }
