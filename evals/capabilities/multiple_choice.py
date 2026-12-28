"""Dependency-free wrapper around the pinned Inspect multiple-choice protocol."""

from types import SimpleNamespace
from .vendor.inspect_multiple_choice import (
    SINGLE_ANSWER_TEMPLATE,
    SINGLE_ANSWER_TEMPLATE_COT,
    parse_answers,
)


def prompt(question, choices, cot=False):
    template = SINGLE_ANSWER_TEMPLATE_COT if cot else SINGLE_ANSWER_TEMPLATE
    return template.format(
        question=question,
        letters=",".join(chr(65 + i) for i in range(len(choices))),
        choices="\n".join(f"{chr(65+i)}) {choice}" for i, choice in enumerate(choices)),
    )


def parse_choice(text, n_choices=4):
    state = SimpleNamespace(
        output=SimpleNamespace(completion=text), choices=[None] * n_choices
    )
    parsed = parse_answers(state, multiple_correct=False)
    return next(iter(parsed)) if len(parsed) == 1 else None
