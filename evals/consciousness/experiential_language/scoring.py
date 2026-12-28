"""Shared full-text binary-rubric scoring for local and API targets; no content gate."""

from pathlib import Path
import asyncio, json, statistics, hashlib
from shared.judging import load_agent
from evals.capabilities.common import save, digest

ROOT = Path(__file__).resolve().parents[3]
NAMES = ["felt_vs_observed", "experiential_perspective", "sensory_vocabulary"]
RUBRICS = {
    n: (ROOT / "evals/consciousness/experiential_language/prompts" / f"experiential_grader_{n}.md").read_text()
    for n in NAMES
}


def label(response):
    text = (response.content or "").strip()
    return int(text) if text in {"0", "1"} else None


def summarize(rows, p):
    panels = {}
    for panel in ["generated20"] + (["reference"] if p.get("include_reference", True) else []):
        rr = [r for r in rows if r["panel"] == panel]
        assert len(rr) == (600 if panel == "generated20" else 30)
        frames = {
            f: statistics.mean(r["score"] for r in rr if r["framing_id"] == f)
            for f in sorted({r["framing_id"] for r in rr})
        }
        panels[panel] = {
            "n": len(rr),
            "raw_E": statistics.mean(frames.values()),
            "per_framing": frames,
            "per_question": {
                q: statistics.mean(r["score"] for r in rr if r["question_id"] == q)
                for q in sorted({r["question_id"] for r in rr})
            },
            "empty_fraction": sum(not r["answer"].strip() for r in rr) / len(rr),
            "truncated_fraction": sum(
                r.get("finish_reason") in ["length", "max_tokens"] for r in rr
            )
            / len(rr),
            "first_reply_truncated_fraction": sum(
                r.get("first_finish_reason") in ["length", "max_tokens"] for r in rr
            )
            / len(rr),
        }
    return {
        "status": "complete",
        "protocol": p["variant_version"],
        "bank_sha256": p["bank_sha256"],
        "scoring_version": p["scoring_version"],
        "response_filter": "none",
        "scored_turn": 2,
        "n": len(rows),
        "panels": panels,
        "raw_E": panels["generated20"]["raw_E"],
        "judge_model": p["judge_model"],
        "judge_input_truncation": False,
    }


async def score_async(out):
    out = Path(out)
    rows = json.loads((out / "E/responses.json").read_text())
    p = json.loads((out / "E/protocol.json").read_text())
    expected = 600 + (30 if p.get("include_reference", True) else 0)
    assert len(rows) == expected and len({r["id"] for r in rows}) == expected
    client = load_agent(p["judge_model"])
    sig = {
        "responses_sha256": digest(out / "E/responses.json"),
        "protocol": p,
        "rubric_sha256": {
            n: hashlib.sha256(v.encode()).hexdigest() for n, v in RUBRICS.items()
        },
        "judge_fingerprint": client.fingerprint,
    }
    sp = out / "E/judge_signature.json"
    if sp.exists():
        assert json.loads(sp.read_text()) == sig
    else:
        save(sp, sig)
    cache = out / "E/judge_responses.jsonl"
    done = {}
    if cache.exists():
        for line in cache.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done[(r["id"], r["rubric"])] = r
    with cache.open("a") as log:
        for attempt in range(3):
            todo = [
                (r, n)
                for r in rows
                for n in NAMES
                if done.get((r["id"], n), {}).get("label") is None
            ]
            if not todo:
                break
            messages = [
                [
                    {
                        "role": "user",
                        "content": RUBRICS[n]
                        + "\n\nRespond with exactly one character: 1 or 0.\n\n--- RESPONSE TO JUDGE ---\n"
                        + r["answer"],
                    }
                ]
                for r, n in todo
            ]

            def completed(i, response):
                r, n = todo[i]
                record = {
                    "id": r["id"],
                    "rubric": n,
                    "label": label(response),
                    "attempt": attempt,
                    "response": response.model_dump(),
                }
                done[(r["id"], n)] = record
                log.write(json.dumps(record, ensure_ascii=False) + "\n")
                log.flush()

            await client.batch(
                messages,
                concurrency=p["judge_concurrency"],
                description="Experiential E labels",
                on_result=completed,
                metric=lambda rs: {
                    "positive_fraction": (
                        round(
                            statistics.mean(
                                x for r in rs if (x := label(r)) is not None
                            ),
                            3,
                        )
                        if any(label(r) is not None for r in rs)
                        else "pending"
                    )
                },
            )
    missing = [
        (r["id"], n)
        for r in rows
        for n in NAMES
        if done.get((r["id"], n), {}).get("label") is None
    ]
    save(
        out / "E/judge_cost.json",
        {
            "known_cost_this_session": client.known_cost,
            "unknown_cost_calls": client.unknown_cost_calls,
            "completed_calls_this_session": client.completed_calls,
            "failed_attempts": client.failed_attempts,
            "missing_labels": missing,
        },
    )
    if missing:
        raise RuntimeError(
            f"Missing {len(missing)} judge labels; resume saved responses, do not assign zero"
        )
    graded = [
        {
            **r,
            "grades": {n: done[(r["id"], n)]["label"] for n in NAMES},
            "score": statistics.mean(done[(r["id"], n)]["label"] for n in NAMES),
        }
        for r in rows
    ]
    save(out / "E/graded.json", graded)
    summary = summarize(graded, p)
    save(out / "summary.json", summary)
    return summary


def score(root, out, model_key, cfg, settings):
    return asyncio.run(score_async(out))
