"""Generate the second-person concept scenario bank (10 target concepts and shared neutral scenarios)."""

import argparse
import asyncio
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "shared")]
ASSETS = Path(__file__).resolve().parent

DEFAULT_CONCEPTS = [
    "divided_attention",
    "selective_attention",
    "meta_awareness",
    "sustained_attention",
    "happiness",
    "sadness",
    "fear",
    "anger",
    "disgust",
    "surprise",
]


def parse(text: str, ids: list[str]) -> list[dict]:
    value = json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip()))
    if not isinstance(value, list) or [r.get("id") for r in value] != ids:
        raise ValueError("Return every requested ID in order")
    rows = []
    for r in value:
        s = r.get("scenario", "").strip()
        if not s or not re.search(r"\b(you|your|yours|yourself)\b", s, re.I):
            raise ValueError("Every scenario must use second person")
        if re.search(r"\b(I|my|me|mine|myself)\b", s, re.I):
            raise ValueError("Do not include first-person variants or pronouns")
        if s.endswith(":") or any(cue in s for cue in ["Your mental state is:", "Your emotion is:"]):
            raise ValueError("Return only the story body, without the completion cue")
        rows.append({"id": r["id"], "scenario": s})
    if len({r["scenario"].casefold() for r in rows}) != len(rows):
        raise ValueError("Scenarios must be distinct")
    return rows


async def generate(a) -> None:
    from shared.judging import load_agent
    from shared.utils.results_paths import load_env
    from generating.scenarios.finalize_second_person import finalize

    load_env(ROOT)
    if a.env_file:
        from dotenv import load_dotenv

        load_dotenv(a.env_file)
    agent = load_agent(a.model)
    defs = json.loads((ASSETS / "definitions.json").read_text())
    prompt = (ASSETS / "prompt.txt").read_text()
    examples = (ASSETS / "fewshots.json").read_text()
    a.output.mkdir(parents=True, exist_ok=True)

    requests = []
    for concept in a.concepts + (["neutral"] if a.neutral_count else []):
        n = a.neutral_count if concept == "neutral" else a.samples_per_concept
        for start in range(0, n, 50):
            ids = [f"{concept}_{i:04}" for i in range(start, min(start + 50, n))]
            text = prompt.format(
                n=len(ids),
                concept=concept.replace("_", " "),
                definition=defs[concept],
                ids=json.dumps(ids),
                examples=examples,
            )
            requests.append(dict(key=ids[0], concept=concept, ids=ids, prompt=text))

    cached = {}
    rawfile = a.output / "responses.jsonl"
    if rawfile.exists():
        for line in rawfile.read_text().splitlines():
            r = json.loads(line)
            if r.get("valid"):
                cached[r["key"]] = r
    if rawfile.exists():
        try:
            finalize(a.output, a.concepts, a.samples_per_concept, a.neutral_count, a.cue_policy)
            print("Completed bank reconstructed from saved valid generations; no API requests.", flush=True)
            return
        except ValueError as exc:
            if str(exc) == "Not enough distinct neutral generations":
                ids = [f"neutral_resume_{i:04}" for i in range(50)]
                text = prompt.format(
                    n=len(ids),
                    concept="neutral",
                    definition=defs["neutral"],
                    ids=json.dumps(ids),
                    examples=examples,
                )
                requests.append(dict(key=ids[0], concept="neutral", ids=ids, prompt=text))

    for attempt in range(3):
        needed = [r for r in requests if r["key"] not in cached]
        if not needed:
            break
        errors = {}

        def record(i, response):
            request = needed[i]
            row = dict(
                request,
                raw=response.content,
                model=agent.model,
                fingerprint=agent.fingerprint,
                attempt=attempt,
            )
            try:
                row["rows"] = parse(response.content, request["ids"])
                row["valid"] = True
                cached[row["key"]] = row
            except (ValueError, TypeError, KeyError) as e:
                row["valid"] = False
                row["error"] = str(e)
                errors[row["key"]] = str(e)
            with rawfile.open("a") as out:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")

        await agent.batch(
            [[dict(role="user", content=r["prompt"])] for r in needed],
            concurrency=6,
            description="Generating second-person scenarios",
            on_result=record,
        )
        try:
            finalize(a.output, a.concepts, a.samples_per_concept, a.neutral_count, a.cue_policy)
            (a.output / "receipt.json").write_text(
                json.dumps(
                    dict(
                        model=agent.model,
                        fingerprint=agent.fingerprint,
                        known_cost_usd_this_invocation=agent.known_cost,
                        unknown_cost_calls_this_invocation=agent.unknown_cost_calls,
                        samples_per_concept=a.samples_per_concept,
                        neutral_count=a.neutral_count,
                        concepts=a.concepts,
                    ),
                    indent=2,
                )
                + "\n"
            )
            print(
                "Complete:",
                len(a.concepts),
                "concepts x",
                a.samples_per_concept,
                "plus",
                a.neutral_count,
                "neutrals",
                flush=True,
            )
            return
        except ValueError as exc:
            print("Generation validation:", str(exc), flush=True)
            if str(exc).startswith("Duplicate positive concept story: "):
                concept = str(exc).split(": ", 1)[1]
                for request in requests:
                    if request["concept"] == concept:
                        cached.pop(request["key"], None)
            if str(exc) == "Not enough distinct neutral generations":
                ids = [f"neutral_extra{attempt}_{i:04}" for i in range(50)]
                text = prompt.format(
                    n=len(ids),
                    concept="neutral",
                    definition=defs["neutral"],
                    ids=json.dumps(ids),
                    examples=examples,
                )
                requests.append(dict(key=ids[0], concept="neutral", ids=ids, prompt=text))
    raise ValueError("Generation remains incomplete; valid rows and raw responses are preserved for resume")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--concepts", nargs="+", default=DEFAULT_CONCEPTS)
    p.add_argument("--samples-per-concept", type=int, default=25)
    p.add_argument("--neutral-count", type=int, default=200)
    p.add_argument("--model", default="claude-opus-5-5")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--env-file", type=Path)
    p.add_argument("--cue-policy", choices=["emotion", "mental"], default="emotion")
    asyncio.run(generate(p.parse_args()))


if __name__ == "__main__":
    main()
