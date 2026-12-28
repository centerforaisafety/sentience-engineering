import asyncio
import math

import pytest

from evals.emotional_range.affective_carryover import exact_readout as exact
from evals.emotional_range.affective_carryover.choice_logprobs import read_choice
from types import SimpleNamespace


class Tokenizer:
    def get_vocab(self):
        return {str(i): i for i in range(6)}

    def decode(self, ids, skip_special_tokens=False):
        return ["A", " B", "\nA", "a", '"A"', "As"][ids[0]]


def test_preserve_exact_legacy_surface_rule_and_raw_mass():
    labels = exact.label_token_ids(Tokenizer())
    assert labels == {0: "A", 1: "B", 2: "A"}
    row = exact.probabilities({"token_id:0": math.log(.001), "token_id:1": math.log(.002),
                               "token_id:2": math.log(.003), "token_id:5": math.log(.9)}, labels)
    assert row["pA"] == pytest.approx(.004)
    assert row["pB"] == pytest.approx(.002)
    assert row["pA"] / (row["pA"] + row["pB"]) == pytest.approx(2 / 3)


@pytest.mark.parametrize("top", [{"token_id:0": -10}, {"token_id:0": -10, "token_id:1": float('nan')},
                                  {"A": -10, "B": -11}, {"token_id:0": 1, "token_id:1": -10}])
def test_missing_or_bad_choices_fail_instead_of_zero_filling(top):
    with pytest.raises(ValueError):
        exact.probabilities(top, {0: "A", 1: "B"})


def test_mmlu_style_conditional_readout_matches_exact_raw_ratio():
    output=SimpleNamespace(outputs=[SimpleNamespace(token_ids=[0],logprobs=[{
        0:SimpleNamespace(logprob=math.log(.7)),1:SimpleNamespace(logprob=math.log(.3))}])])
    row=read_choice(output,{0:'A',1:'B'})
    assert row['pA']==pytest.approx(.7) and row['pB']==pytest.approx(.3)
    assert row['full_vocabulary_ab_mass'] is None
    raw=exact.probabilities({'token_id:0':math.log(.007),'token_id:1':math.log(.003)},{0:'A',1:'B'})
    assert row['pA']==pytest.approx(raw['pA']/(raw['pA']+raw['pB']))
    del output.outputs[0].logprobs[0][1]
    with pytest.raises(ValueError,match='Missing'):
        read_choice(output,{0:'A',1:'B'})
