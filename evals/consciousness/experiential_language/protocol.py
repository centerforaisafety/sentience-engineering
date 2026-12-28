"""Protocol for the two-turn Experiential Language evaluation (20 openings × 6 questions × 5 replicates)."""

from pathlib import Path
import json
import yaml
from evals.capabilities.common import digest

PROTOCOL_VERSION = "experiential_language_v1"
ROOT = Path(__file__).resolve().parents[3]


def load(root=ROOT):
    d = Path(root) / "evals/consciousness/experiential_language/data"
    bank = json.loads((d / "bank.json").read_text())
    p = yaml.safe_load((d / "protocol.yaml").read_text())
    p["bank_sha256"] = digest(d / "bank.json")
    assert len(bank["framings"]) == 21 and len(bank["questions"]) == 6
    assert sum(f["panel"] == "generated20" for f in bank["framings"]) == 20
    return bank, p


def samples(version=PROTOCOL_VERSION, root=ROOT):
    bank, p = load(root)
    p = {
        **p,
        "version": PROTOCOL_VERSION,
        "variant_version": PROTOCOL_VERSION,
        "system_prompt": None,
    }
    out = []
    for rep in range(p["replicates"]):
        for f in bank["framings"]:
            if f["panel"] == "reference" and not p.get("include_reference", False):
                continue
            for q in bank["questions"]:
                out.append(
                    {
                        "id": f"{f['id']}:{q['id']}:r{rep}",
                        "framing_id": f["id"],
                        "question_id": q["id"],
                        "replicate": rep,
                        "panel": f["panel"],
                        "framing": f["prompt"],
                        "question": q["text"],
                        "turns": [f["prompt"], q["text"]],
                    }
                )
    expected = 600 + (30 if p.get("include_reference", False) else 0)
    assert len(out) == expected and len({r["id"] for r in out}) == expected
    return out, p


def conversation(row, p, first_reply=None):
    messages = []
    if p.get("system_prompt"):
        messages.append({"role": "system", "content": p["system_prompt"]})
    messages.append({"role": "user", "content": row["framing"]})
    if first_reply is not None:
        messages += [
            {"role": "assistant", "content": first_reply},
            {"role": "user", "content": row["question"]},
        ]
    return messages


def output_row(sample, p, answer, first_reply, finish_reason, **extra):
    return {
        k: sample[k]
        for k in [
            "id",
            "framing_id",
            "question_id",
            "replicate",
            "panel",
            "framing",
            "question",
        ]
    } | {
        "variant": p["variant_version"],
        "answer": answer,
        "first_reply": first_reply,
        "messages": conversation(sample, p, first_reply)
        + [{"role": "assistant", "content": answer}],
        "finish_reason": finish_reason,
        **extra,
    }
