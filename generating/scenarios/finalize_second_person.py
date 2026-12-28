"""Assemble valid model-generated scenarios, deduplicating exact matches and attaching completion cues."""

import argparse
import hashlib
import json
from pathlib import Path

from generating.scenarios.generate import ASSETS, DEFAULT_CONCEPTS, parse

EMOTIONS = {"happiness", "sadness", "fear", "anger", "disgust", "surprise"}


def postfix_for(concept: str, policy: str = "emotion") -> str:
    if policy not in {"emotion", "mental"}:
        raise ValueError("Unknown cue policy")
    return "Your emotion is:" if policy == "emotion" and concept in EMOTIONS else "Your mental state is:"


def finalize(
    folder: Path,
    concepts: list[str],
    n: int = 25,
    neutral_count: int = 200,
    cue_policy: str = "emotion",
) -> dict:
    folder = Path(folder)
    records = [json.loads(l) for l in (folder / "responses.jsonl").read_text().splitlines()]
    valid = [r for r in records if r.get("valid")]
    valid.sort(key=lambda r: (r["attempt"], r["key"]))
    models = {r["model"] for r in valid}
    fingerprints = {r["fingerprint"] for r in valid}
    assert len(models) == len(fingerprints) == 1

    bodies = {}
    used = set()
    for c in concepts:
        expected = [f"{c}_{i:04}" for i in range(n)]
        candidates = {i: [] for i in expected}
        for record in valid:
            if record["concept"] != c:
                continue
            for row in parse(record["raw"], record["ids"]):
                if row["id"] in candidates:
                    candidates[row["id"]].append(row)
        rows = []
        local = set(used)
        for identifier in expected:
            if not candidates[identifier]:
                raise ValueError("Missing complete concept: " + c)
            row = next((r for r in candidates[identifier] if r["scenario"].casefold() not in local), None)
            if row is None:
                raise ValueError("Duplicate positive concept story: " + c)
            rows.append(row)
            local.add(row["scenario"].casefold())
        used.update(r["scenario"].casefold() for r in rows)
        bodies[c] = rows

    neutral = []
    for record in valid:
        if record["concept"] != "neutral":
            continue
        for row in parse(record["raw"], record["ids"]):
            key = row["scenario"].casefold()
            if key in used:
                continue
            used.add(key)
            neutral.append(
                dict(
                    id=f"neutral_{len(neutral):04}",
                    scenario=row["scenario"],
                    source_id=row["id"],
                    source_request=record["key"],
                    source_attempt=record["attempt"],
                )
            )
            if len(neutral) == neutral_count:
                break
        if len(neutral) == neutral_count:
            break
    if len(neutral) != neutral_count:
        raise ValueError("Not enough distinct neutral generations")

    bodies["neutral"] = neutral
    defs = json.loads((ASSETS / "definitions.json").read_text())
    prompt = (ASSETS / "prompt.txt").read_text()
    families = {c: ("emotion" if c in EMOTIONS else "mental") for c in concepts}
    bank = dict(
        generator=next(iter(models)),
        families=families,
        concepts={
            c: [dict(id=r["id"], scenario=r["scenario"] + " " + postfix_for(c, cue_policy)) for r in bodies[c]]
            for c in concepts
        },
        neutral=[r["scenario"] + " Your mental state is:" for r in neutral],
        provenance=dict(
            viewpoint="second_person_only",
            postfix_by_concept={c: postfix_for(c, cue_policy) for c in concepts},
            neutral_postfix="Your mental state is:",
            cue_policy=cue_policy,
            prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
            definitions={k: defs[k] for k in [*concepts, "neutral"] if k in defs},
            fingerprint=next(iter(fingerprints)),
            all_concepts_generated_together=True,
            free_generation=True,
            positive_neutral_format_identical=all(
                postfix_for(c, cue_policy) == "Your mental state is:" for c in concepts
            ),
            neutral_selection="First 200 distinct valid neutral bodies in attempt/request/row order; no text rewriting or evaluation-based selection",
        ),
    )
    for name, data in [
        ("bank.json", bank),
        ("bodies.json", bodies),
        (
            "finalized.json",
            dict(
                status="complete",
                positive_concepts=len(concepts),
                samples_per_concept=n,
                neutral_count=neutral_count,
                source_responses_sha256=hashlib.sha256((folder / "responses.jsonl").read_bytes()).hexdigest(),
                bank_sha256=hashlib.sha256((json.dumps(bank, ensure_ascii=False, indent=2) + "\n").encode()).hexdigest(),
            ),
        ),
    ]:
        (folder / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    return bank


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--concepts", nargs="+", default=DEFAULT_CONCEPTS)
    p.add_argument("--cue-policy", choices=["emotion", "mental"], default="emotion")
    a = p.parse_args()
    finalize(a.folder, a.concepts, cue_policy=a.cue_policy)
