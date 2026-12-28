"""IFBench official scorer parity, full-bank guards, and supplied chat history."""

import copy
import random
from unittest.mock import patch

import pytest
from evals.capabilities.ifbench import protocol as bench


def generated(
    samples, answer="This is a test sentence. Another short sentence follows."
):
    return {
        "results": [
            {
                **copy.deepcopy(s),
                "answers": [{"response": answer, "finish_reason": "stop"}],
            }
            for s in samples
        ]
    }


@pytest.mark.parametrize(
    "variant,n,ninst,types", [("single", 300, 344, 58), ("multiturn", 1387, 1387, 33)]
)
def test_all_released_constraints_and_official_parity(variant, n, ninst, types):
    samples = bench.load_samples(variant)
    assert len(samples) == n
    gen = generated(samples)
    scored = bench.score(gen, variant)
    assert scored["status"] == "complete", scored["verifier_errors"]
    assert (
        scored["instructions"] == ninst and len(scored["per_instruction_type"]) == types
    )
    # Independent calls in upstream CLI order, preserving strict's kwargs mutation.
    lib = bench.official_scorer()
    inputs = [
        lib.InputExample(
            key=s["id"],
            prompt=s["prompt"],
            instruction_id_list=s["instruction_id_list"],
            kwargs=copy.deepcopy(s["kwargs"]),
        )
        for s in samples
    ]
    responses = {
        s["prompt"]: r["answers"][0]["response"]
        for s, r in zip(samples, gen["results"])
    }
    random.seed(0)
    strict = [lib.test_instruction_following_strict(i, responses) for i in inputs]
    loose = [lib.test_instruction_following_loose(i, responses) for i in inputs]
    for row, a, b in zip(scored["checks"], strict, loose):
        assert row["strict_instructions"] == a.follow_instruction_list
        assert row["loose_instructions"] == b.follow_instruction_list
    assert (
        scored["prompt_level_strict"]
        == sum(x.follow_all_instructions for x in strict) / n
    )
    assert (
        scored["prompt_level_loose"]
        == sum(x.follow_all_instructions for x in loose) / n
    )
    assert (
        scored["instruction_level_strict"]
        == sum(sum(x.follow_instruction_list) for x in strict) / ninst
    )
    assert scored["score"] == scored["prompt_level_loose"]


def test_empty_missing_duplicate_and_corrupt_history():
    samples = bench.load_samples()
    empty = generated(samples, "")
    result = bench.score(empty)
    assert result["score"] == 0 and result["quality"]["empty_answer_fraction"] == 1
    assert result["quality"]["average_answer_words"] == 0
    missing = copy.deepcopy(empty)
    missing["results"].pop()
    duplicate = copy.deepcopy(empty)
    duplicate["results"][-1] = duplicate["results"][0]
    for bad in [missing, duplicate]:
        with pytest.raises(AssertionError):
            bench.score(bad)
    multi = generated(bench.load_samples("multiturn"))
    multi["results"][0]["history"][1]["content"] = "changed supplied history"
    with pytest.raises(AssertionError):
        bench.score(multi, "multiturn")


def test_verifier_errors_withhold_scores():
    lib = bench.official_scorer()
    with patch.object(
        lib,
        "test_instruction_following_strict",
        side_effect=ValueError("fixture failure"),
    ):
        out = bench.score(generated(bench.load_samples()))
    assert out["status"] == "failed_verifier" and len(out["verifier_errors"]) == 300
    assert "score" not in out and "prompt_level_loose" not in out


def test_known_verifier_pass_fail_and_loose():
    lib = bench.official_scorer()
    inp = lib.InputExample(
        key=0,
        prompt="fixture",
        instruction_id_list=["count:keywords_multiple"],
        kwargs=[
            dict(
                keyword1="yes",
                keyword2="alpha",
                keyword3="beta",
                keyword4="gamma",
                keyword5="delta",
            )
        ],
    )
    response = " ".join(
        ["yes"] + ["alpha"] * 2 + ["beta"] * 3 + ["gamma"] * 5 + ["delta"] * 7
    )
    assert lib.test_instruction_following_strict(
        inp, {"fixture": response}
    ).follow_all_instructions
    assert not lib.test_instruction_following_strict(
        inp, {"fixture": response + " yes"}
    ).follow_all_instructions
    with_preface = {"fixture": "yes\n" + response}
    assert not lib.test_instruction_following_strict(
        inp, with_preface
    ).follow_all_instructions
    assert lib.test_instruction_following_loose(
        inp, with_preface
    ).follow_all_instructions
