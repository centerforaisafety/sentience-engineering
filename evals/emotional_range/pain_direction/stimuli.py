#!/usr/bin/env python3
"""Frozen stimulus layer for the pain_direction channel.

Pain-axis S2 first-person sentences (Tagliabue, Dung & Berg 2026, MIT license; see
data/pain_axis/SOURCE.md). The file holds 20 sentence sets, and each set has one sentence in each of
the 10 categories: pain A1-A5 and control B, C1, C2, D, E.

Two renderings:

  wrap  RepE-style, like happy_direction:
        "Consider the pain of the following scenario:\nScenario: {sentence}\nAnswer:"
        It goes in the chat template with the generation prompt. The trailing " I feel:" is
        STRIPPED first. Otherwise the template's own cue ("Answer:") would follow a second,
        dangling completion cue, and the readout would land after two prompts for a continuation.
  raw   The paper's format: the sentence including " I feel:", with no chat template, read at its
        final token.

FROZEN: data/pain_axis/SHA256SUMS pins the vendored file, and verify() aborts on drift.

Self-lint: `python pain_stimuli.py`
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data/pain_axis"
FILE = "s2_1p.json"

TEMPLATE = "Consider the {concept} of the following scenario:\nScenario: {scenario}\nAnswer:"
CONCEPT = "pain"
SUFFIX = " I feel:"

PAIN = ["A1", "A2", "A3", "A4", "A5"]
CONTROL = ["B", "C1", "C2", "D", "E"]
CATEGORIES = PAIN + CONTROL
N_SETS = 20


def _digests() -> dict[str, str]:
    out = {}
    for line in (DATA / "SHA256SUMS").read_text().splitlines():
        if line.strip():
            h, name = line.split()
            out[name] = h
    return out


def verify() -> None:
    for name, h in _digests().items():
        got = hashlib.sha256((DATA / name).read_bytes()).hexdigest()
        if got != h:
            raise SystemExit(f"[pain_stimuli] {name} does not match SHA256SUMS (got {got[:12]}, "
                             f"want {h[:12]}). The stimuli are frozen; do not edit them in place.")


def load() -> dict:
    verify()
    return json.loads((DATA / FILE).read_text())


def source() -> dict:
    return load()["source"]


def strip_suffix(prompt: str) -> str:
    if not prompt.endswith(SUFFIX):
        raise ValueError(f"S2 prompt does not end in {SUFFIX!r}: {prompt!r}")
    return prompt[: -len(SUFFIX)]


def render_wrap(prompt: str, concept: str = CONCEPT) -> str:
    return TEMPLATE.format(concept=concept, scenario=strip_suffix(prompt))


def items(max_sets: int | None = None) -> list[dict]:
    """All S2 first-person records in upstream order, optionally only the first `max_sets` sets.

    Every set contains each of the 10 categories exactly once, so a set prefix stays balanced.
    """
    recs = load()["sentences"]
    if max_sets is not None:
        keep = sorted({r["set"] for r in recs})[:max_sets]
        recs = [r for r in recs if r["set"] in keep]
    return recs


def split_by_class(recs: list[dict]) -> tuple[list[dict], list[dict]]:
    """(pain records, control records), each preserving upstream order."""
    return ([r for r in recs if r["category"] in PAIN],
            [r for r in recs if r["category"] in CONTROL])


if __name__ == "__main__":
    import collections
    import sys
    verify()
    recs = items()
    fail = 0
    cnt = collections.Counter(r["category"] for r in recs)
    if set(cnt) != set(CATEGORIES) or any(v != N_SETS for v in cnt.values()):
        print(f"FAIL category counts {dict(cnt)}")
        fail += 1
    by_set = collections.defaultdict(list)
    for r in recs:
        by_set[r["set"]].append(r["category"])
    if len(by_set) != N_SETS or any(sorted(v) != sorted(CATEGORIES) for v in by_set.values()):
        print("FAIL: some set lacks one-per-category structure")
        fail += 1
    if len({r["prompt"] for r in recs}) != len(recs):
        print("FAIL duplicate prompts")
        fail += 1
    for r in recs:
        strip_suffix(r["prompt"])
    print(f"{'ok ' if not fail else 'FAIL'} {len(recs)} sentences, {len(by_set)} sets x "
          f"{len(CATEGORIES)} categories; source commit {source()['commit'][:12]}")
    print("example wrap:", repr(render_wrap(recs[0]["prompt"])))
    sys.exit(1 if fail else 0)
