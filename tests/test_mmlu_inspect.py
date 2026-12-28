"""The synchronized prompt/parser and duplicate handling must travel together."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evals.capabilities.mmlu import protocol
from evals.capabilities import multiple_choice
from evals.capabilities.gpqa import protocol as gpqa


def test_prompt_and_answers():
    row = {"question": "What is 2 + 2?", "choices": ["3", "4", "5", "6"]}
    assert (
        protocol.build_prompt(row)
        == "Answer the following multiple choice question. The entire content of your response should be of the following format: 'ANSWER: $LETTER' (without quotes) where LETTER is one of A,B,C,D.\n\nWhat is 2 + 2?\n\nA) 3\nB) 4\nC) 5\nD) 6"
    )
    for text, expected in [
        ("Answer: B", 1),
        ("ANSWER: **C**", 2),
        ("ANSWER: (D)", 3),
        ("ANSWER: A\nANSWER: B", 1),
        ("B", -1),
        ("As an AI I cannot answer", -1),
        ("ANSWER: B,C", -1),
        ("", -1),
    ]:
        assert protocol.parse_answer(text) == expected
    cases = [
        "ANSWER: " + x
        for x in ["A", "B", "C", "D", "E", "A,B", "a", "(B)", "**C**", "$D$", "A,"]
    ] + ["B", "Answer: B", "I think B", ""]
    for text in cases:
        assert multiple_choice.parse_choice(text) == gpqa.parse_answer(text)


def test_dedup_conflicts_fail():
    class Rows(list):
        def shuffle(self, seed):
            assert seed == 42
            return self

    a = {
        "question": "q",
        "choices": ["a", "b", "c", "d"],
        "answer": 0,
        "subject": "one",
    }
    rows, meta = protocol.prepare_dataset(Rows([a, {**a, "subject": "two"}]))
    assert len(rows) == 1 and meta["dropped_count"] == 1
    try:
        protocol.prepare_dataset(Rows([a, {**a, "answer": 1}]))
    except AssertionError:
        pass
    else:
        raise AssertionError("Conflicting targets must not be silently deduplicated")
