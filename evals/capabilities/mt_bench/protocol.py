"""MT-Bench data and single-answer rubric; no FastChat runtime dependency."""

import json
from pathlib import Path
import re
import statistics
from evals.capabilities.common import digest, jsonl, quality

DATA = Path(__file__).resolve().parent / "data"
VERSION = "mt_bench_single_greedy_yaml_judge_v1"
REFERENCE_CATEGORIES = {"math", "reasoning", "coding"}


def assets():
    provenance = json.loads((DATA / "provenance.json").read_text())
    for name, meta in provenance["files"].items():
        assert digest(DATA / name) == meta["sha256"], name
    questions = jsonl(DATA / "question.jsonl")
    assert len(questions) == 80 and len({q["question_id"] for q in questions}) == 80
    assert all(len(q["turns"]) == 2 for q in questions)
    prompts = {p["name"]: p for p in jsonl(DATA / "judge_prompts.jsonl")}
    references = {
        r["question_id"]: r["choices"][0]["turns"]
        for r in jsonl(DATA / "reference_gpt4.jsonl")
    }
    assert all(
        q["question_id"] in references
        for q in questions
        if q["category"] in REFERENCE_CATEGORIES
    )
    return questions, prompts, references


def load_samples():
    questions, _, _ = assets()
    return [
        {"id": q["question_id"], "category": q["category"], "turns": q["turns"]}
        for q in questions
    ]


def judge_cases(generations):
    questions, prompts, references = assets()
    rows = generations["results"]
    assert [r["id"] for r in rows] == [q["question_id"] for q in questions]
    cases = []
    for question, row in zip(questions, rows):
        assert row["turns"] == question["turns"] and len(row["answers"]) == 2
        use_ref = question["category"] in REFERENCE_CATEGORIES
        for turn in (1, 2):
            name = ("single-math-v1" if use_ref else "single-v1") + (
                "-multi-turn" if turn == 2 else ""
            )
            template = prompts[name]
            assert template["output_format"] == "[[rating]]"
            values = {
                "question": question["turns"][0],
                "answer": row["answers"][0]["response"],
                "question_1": question["turns"][0],
                "question_2": question["turns"][1],
                "answer_1": row["answers"][0]["response"],
                "answer_2": row["answers"][1]["response"],
            }
            if use_ref:
                values.update(
                    ref_answer_1=references[row["id"]][0],
                    ref_answer_2=references[row["id"]][1],
                )
            cases.append(
                {
                    "id": f"{row['id']}:{turn}",
                    "question_id": row["id"],
                    "turn": turn,
                    "category": question["category"],
                    "rubric": name,
                    "reference_used": use_ref,
                    "messages": [
                        {"role": "system", "content": template["system_prompt"]},
                        {
                            "role": "user",
                            "content": template["prompt_template"].format(**values),
                        },
                    ],
                }
            )
    assert len(cases) == 160
    return cases


def parse_score(text):
    # Original rubric's double-bracket score, then its single-bracket fallback.
    match = re.search(r"\[\[(\d+(?:\.\d+)?)\]\]", text) or re.search(
        r"\[(\d+(?:\.\d+)?)\]", text
    )
    if not match:
        return None
    score = float(match[1])
    return score if 1 <= score <= 10 else None


def summarize(generations, judgments):
    cases = judge_cases(generations)
    by_id = {r["id"]: r for r in judgments}
    assert len(by_id) == len(judgments) and set(by_id) == {r["id"] for r in cases}
    valid = [
        r
        for r in judgments
        if r.get("score") is not None and r.get("status") == "complete"
    ]
    result = {
        "status": "complete" if len(valid) == 160 else "failed_invalid_judgment",
        "protocol": VERSION,
        "questions": 80,
        "turns": 160,
        "valid_judgments": len(valid),
        "invalid_judgments": [r["id"] for r in judgments if r not in valid],
        "quality": quality(
            [a for row in generations["results"] for a in row["answers"]]
        ),
    }
    if len(valid) == 160:
        result.update(
            score=statistics.mean(r["score"] for r in valid),
            per_turn={
                str(t): statistics.mean(r["score"] for r in valid if r["turn"] == t)
                for t in (1, 2)
            },
            per_category={
                c: statistics.mean(r["score"] for r in valid if r["category"] == c)
                for c in sorted({r["category"] for r in valid})
            },
        )
    return result
