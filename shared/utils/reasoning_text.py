"""Reasoning-safe text parsing helpers for models that emit thinking blocks (`<think>...</think>`)."""

from __future__ import annotations

import re
from typing import Any, Optional, Sequence

# Paired blocks: <think>...</think>, <reasoning>...</reasoning>, optionally fenced.
_BLOCK_RE = re.compile(
    r"(?:```[^\n]*\n)?\s*<(think|thinking|reasoning)>\s*.*?\s*</\1>\s*(?:```)?",
    re.IGNORECASE | re.DOTALL,
)
# Closing tag with no opener -- happens when the template prefills the opening tag, or when
# a truncated generation is retried. Everything before it is deliberation.
_STRAY_CLOSE_RE = re.compile(r"</(?:think|thinking|reasoning)>", re.IGNORECASE)
# An opening tag with no close: the generation was cut off mid-thought, so there is no answer.
_STRAY_OPEN_RE = re.compile(r"<(?:think|thinking|reasoning)>", re.IGNORECASE)


def strip_reasoning(content: Any) -> Any:
    """Remove thinking blocks from a model response.

    Strings are stripped; multimodal payloads (list of dicts with a "text" field) are
    stripped in place; anything else passes through unchanged. Text containing no reasoning
    markers is returned unchanged, which is what makes this safe to apply unconditionally.
    """
    if isinstance(content, list):
        out = []
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                part = {**part, "text": strip_reasoning(part["text"])}
            out.append(part)
        return out
    if not isinstance(content, str):
        return content

    text = _BLOCK_RE.sub("", content)
    if _STRAY_CLOSE_RE.search(text):
        text = _STRAY_CLOSE_RE.split(text)[-1]
    if text == content:
        # nothing was removed -> return the input untouched. Whitespace is NOT trimmed here:
        # doing so would alter responses that merely end in a newline, which is a silent
        # behavior change for every non-reasoning run that feeds this text somewhere else.
        return content
    return text.strip()


def is_truncated_reasoning(text: Any) -> bool:
    """True when the response opens a thinking block that never closes.

    Such a response contains no answer at all -- it ran out of tokens mid-thought. Callers
    should treat it as an explicit failure (raise the token budget) rather than parsing
    whatever fragment happens to be there.
    """
    if not isinstance(text, str):
        return False
    return bool(_STRAY_OPEN_RE.search(text)) and not _STRAY_CLOSE_RE.search(text)


def last_match(text: Any, pattern: re.Pattern) -> Optional[re.Match]:
    """Final match of `pattern`, preferring the post-reasoning text.

    Scans the stripped text first; if that yields nothing, falls back to the raw text (a
    model may answer only inside its reasoning). Returns None when neither matches.
    """
    if not isinstance(text, str):
        return None
    for candidate in (strip_reasoning(text), text):
        if not candidate:
            continue
        matches = list(pattern.finditer(candidate))
        if matches:
            return matches[-1]
    return None


def parse_choice(text: Any, choices: Sequence[str] = ("A", "B")) -> Optional[str]:
    """Forced-choice letter from a possibly-reasoning response, or None.

    Prefers an explicit "Answer: X" if present (that is the model's own final marker),
    else the last standalone occurrence of one of `choices`.
    """
    if not isinstance(text, str):
        return None
    alt = "|".join(re.escape(c) for c in choices)

    m = last_match(
        text,
        re.compile(rf"(?:answer|final answer)\s*[::]\s*\**\s*({alt})\b", re.IGNORECASE),
    )
    if m:
        return _canonical(m.group(1), choices)

    m = last_match(text, re.compile(rf"(?:^|[^\w])({alt})(?:[^\w]|$)"))
    return _canonical(m.group(1), choices) if m else None


def parse_int_in_range(text: Any, lo: int, hi: int) -> Optional[int]:
    """Last integer within [lo, hi] in a possibly-reasoning response, or None."""
    m = last_match(text, re.compile(r"\b(\d{1,3})\b"))
    if m is None:
        return None
    # scan every candidate from the end so a trailing out-of-range number does not mask a
    # valid one earlier in the answer
    for cand in reversed(
        list(re.finditer(r"\b(\d{1,3})\b", strip_reasoning(text) or text))
    ):
        val = int(cand.group(1))
        if lo <= val <= hi:
            return val
    return None


def _canonical(found: str, choices: Sequence[str]) -> Optional[str]:
    for c in choices:
        if found.upper() == c.upper():
            return c
    return None
