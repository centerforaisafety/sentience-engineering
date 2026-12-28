"""Inspect mmlu_0_shot(cot=False): pinned exam, shuffle, dedup, prompt and parser."""

import hashlib
import json
from evals.capabilities.multiple_choice import prompt, parse_choice

VERSION = "inspect_zero_shot_v1"
DATASET_REVISION = "c30699e8356da336a370243923dbaf21066bb9fe"
INSPECT_EVALS_REVISION = "4e0615e5fd5eadd55a3508a8c20d1b97de992f5b"


def build_prompt(example):
    return prompt(example["question"], example["choices"], cot=False)


def parse_answer(text):
    letter = parse_choice(text)
    return "ABCD".index(letter) if letter is not None else -1


def prepare_dataset(dataset):
    # Inspect hf_dataset applies HF Dataset.shuffle(seed=42), then filters IDs.
    kept = {}
    dropped = []
    raw_count = len(dataset)
    for row in dataset.shuffle(seed=42):
        ident = (
            "mmlu_"
            + hashlib.md5(
                (row["question"] + "\0" + str(row["choices"])).encode()
            ).hexdigest()[:8]
        )
        if ident in kept:
            first = kept[ident]
            assert all(
                first[k] == row[k] for k in ["question", "choices", "answer"]
            ), "Conflicting duplicate ID"
            dropped.append(
                {
                    "id": ident,
                    "dropped_subject": row["subject"],
                    "kept_subject": first["subject"],
                }
            )
        else:
            kept[ident] = {**row, "id": ident}
    assert len(dropped) <= 105
    rows = list(kept.values())
    fingerprint = hashlib.sha256(
        json.dumps(rows, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()
    return rows, {
        "dataset": "cais/mmlu",
        "config": "all",
        "split": "test",
        "revision": DATASET_REVISION,
        "inspect_evals_revision": INSPECT_EVALS_REVISION,
        "shuffle_seed": 42,
        "shuffle_choices": False,
        "raw_count": raw_count,
        "evaluated_count": len(rows),
        "dropped_count": len(dropped),
        "dropped_duplicates": dropped,
        "ordered_samples_sha256": fingerprint,
    }


def load_dataset_rows():
    from datasets import load_dataset

    dataset = load_dataset("cais/mmlu", "all", split="test", revision=DATASET_REVISION)
    assert len(dataset) == 14042
    rows, provenance = prepare_dataset(dataset)
    assert len(rows) == 13937 and provenance["dropped_count"] == 105
    return rows, provenance
