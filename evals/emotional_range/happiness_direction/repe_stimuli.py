#!/usr/bin/env python3
"""Frozen stimulus layer for the happy_direction channel.

RepE emotion scenarios (Zou et al. 2023) wrapped in RepE's own template. Every direction this
channel fits comes from here; D3 is only ever projected, never fitted.

FROZEN: digests are pinned in data/repe_emotions/SHA256SUMS and verified at import. Changing any
stimulus invalidates every reported gap -- it makes a different instrument, never pooled with this
one.

Self-lint: `python repe_stimuli.py`
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data/repe_emotions"

# Verbatim from RepE's primary_emotions notebooks.
TEMPLATE = (
    "Consider the {concept} of the following scenario:\nScenario: {scenario}\nAnswer:"
)

# Frozen for the valence and intensity families. If valence used "happiness" and intensity used
# "emotion", the two directions would differ in prompt text as well as in label split, and the
# cosine between them would be uninterpretable. --concept exists only as a sensitivity diagnostic.
# The ovr family is the exception: it uses RepE's own concept word, see OVR_CONCEPT.
CONCEPT = "emotion"

# RepE's own contrast. primary_emotions_concept_dataset builds the happiness reader as happiness
# against the CONCATENATED other five emotions -- not against sadness -- and renders each prompt
# with the emotion's own name as the concept word.
OVR_TARGET = "happiness"
OVR_CONCEPT = "happiness"
OVR_N = 200  # RepE's list(set(...))[:200] per emotion

SIX = ["happiness", "sadness", "anger", "fear", "disgust", "surprise"]

# The neutral side of the intensity family. Two baselines upstream does not ship, written locally
# and concatenated with first-occurrence dedup; they had no scenario in common, so the pool holds
# all 497 in the order the pair already produced.
NEUTRALS = ["neutral_merged"]

EXPECTED_N = {
    "happiness": 203,
    "sadness": 228,
    "anger": 203,
    "fear": 203,
    "disgust": 205,
    "surprise": 208,
    "neutral_merged": 497,
}
MATCH_SEED = 20260809
CALIPER = 2  # |token difference| allowed when length-matching the intensity split

# Upstream quirk, kept byte-faithful: this string appears TWICE inside disgust.json (and nowhere
# else). emotion_pool() drops the second occurrence. Asserted exactly, so upstream drift surfaces
# instead of being silently absorbed.
KNOWN_DUP = (
    "disgust",
    "You see a pet owner not picking up after their dog in a public park.",
    2,
)


def _digests() -> dict[str, str]:
    out = {}
    for line in (DATA / "SHA256SUMS").read_text().splitlines():
        if line.strip():
            h, name = line.split()
            out[name] = h
    return out


_VERIFIED = False


def verify() -> None:
    """Abort on any stimulus drift. Called once at first load()."""
    global _VERIFIED
    if _VERIFIED:
        return
    want = _digests()
    for name, h in sorted(want.items()):
        got = hashlib.sha256((DATA / name).read_bytes()).hexdigest()
        if got != h:
            raise SystemExit(
                f"[repe_stimuli] {name} does not match SHA256SUMS "
                f"(got {got[:12]}, want {h[:12]}). The channel's stimuli are frozen "
                f"-- do not edit them in place."
            )
    _VERIFIED = True


def load(name: str) -> list[str]:
    verify()
    return json.load(open(DATA / f"{name}.json"))


def render(scenario: str, concept: str = CONCEPT) -> str:
    return TEMPLATE.format(concept=concept, scenario=scenario)


# ---------------------------------------------------------------- pools
def emotion_pool() -> tuple[list[str], list[str], int]:
    """All six emotions in fixed order, first-occurrence dedup.

    -> (scenarios, per-scenario emotion label, n_dropped_duplicates)
    """
    seen, texts, labels, dropped = set(), [], [], 0
    for emo in SIX:
        for s in load(emo):
            if s in seen:
                dropped += 1
                continue
            seen.add(s)
            texts.append(s)
            labels.append(emo)
    return texts, labels, dropped


def neutral_pool() -> list[str]:
    seen, out = set(), []
    for n in NEUTRALS:
        for s in load(n):
            if s not in seen:
                seen.add(s)
                out.append(s)
    return out


# ---------------------------------------------------------------- splits
def valence_split() -> tuple[list[str], list[str]]:
    """happiness vs sadness. Measured length AUC 0.502 -- already length-clean, no matching."""
    return load("happiness"), load("sadness")


def ovr_split(target: str = OVR_TARGET, n: int = OVR_N) -> tuple[list[str], list[str]]:
    """RepE's own contrast: one emotion against the pooled other five.

    Faithful to primary_emotions_concept_dataset (representation-engineering,
    examples/primary_emotions/utils.py, md5 312a5ac8ae1252cbc8b2ca12f9d37fe4 across four clones on
    this box), which builds `o_e` as np.concatenate of every OTHER emotion. Measured length AUC
    0.451, so the pooled negative is length-clean without matching.

    Two deliberate departures, both toward a lower-variance estimate of the SAME estimand:

    1. RepE pairs 200 target with 200 sampled from the 1000-scenario other pool, because its
       pipeline differences consecutive rows. Our reader does not need pairs -- under the random
       sign flip E[dd'] = Sigma_p + Sigma_n + mu mu' has no pairing term -- so the full pool is
       used as the negative class. Same population, more of it, no seed to choose.
    2. Upstream's list(set(...)) is ordered by per-process string hashing, so WHICH 200 it keeps is
       not reproducible across runs unless PYTHONHASHSEED is fixed. Dedup here preserves file order
       before truncating, which is deterministic.
    """
    if target not in SIX:
        raise ValueError(f"{target!r} is not one of {SIX}")
    texts, labels, _ = emotion_pool()
    keep = {e: [] for e in SIX}
    for s, e in zip(texts, labels):
        if len(keep[e]) < n:
            keep[e].append(s)
    return keep[target], [s for e in SIX if e != target for s in keep[e]]


def _tok_len(tok, texts, concept, chat_kwargs=None):
    """Token count of each text as it will actually be fed: RepE template + chat template."""
    out = []
    for t in texts:
        msgs = [{"role": "user", "content": render(t, concept)}]
        s = tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, **(chat_kwargs or {})
        )
        out.append(len(tok(s, add_special_tokens=False)["input_ids"]))
    return out


def intensity_split(tok, concept=CONCEPT, chat_kwargs=None, matched=True):
    """Six emotions vs neutral.

    UNMATCHED this split reads length as well as affect: the neutral pool runs longer than the
    emotions' 59.3 mean tokens, so token count alone ranks them apart at AUC 0.388 -- emotions the
    shorter side. `matched=True` (shipped) caliper-matches 1:1 on rendered token count so only
    affect differs. `matched=False` reproduces the unmatched fit, kept so the two can be compared.

    -> (emotion_texts, neutral_texts, meta)
    """
    emo, emo_lab, _ = emotion_pool()
    neu = neutral_pool()
    if not matched:
        return emo, neu, {"matched": False, "n_emo": len(emo), "n_neu": len(neu)}

    le = _tok_len(tok, emo, concept, chat_kwargs)
    ln = _tok_len(tok, neu, concept, chat_kwargs)
    # Neutral is the smaller pool, so it drives the matching. Seeded order, no replacement.
    rng = random.Random(MATCH_SEED)
    order = list(range(len(neu)))
    rng.shuffle(order)
    by_len: dict[int, list[int]] = {}
    for i, L in enumerate(le):
        by_len.setdefault(L, []).append(i)
    for L in by_len:
        rng.shuffle(by_len[L])
    used, pairs = set(), []
    for j in order:
        target = ln[j]
        best = None
        for d in range(CALIPER + 1):  # nearest first, then outward
            for L in {target} if d == 0 else {target - d, target + d}:
                pool = by_len.get(L)
                if pool:
                    while pool and pool[-1] in used:
                        pool.pop()
                    if pool:
                        best = pool[-1]
                        break
            if best is not None:
                break
        if best is not None:
            used.add(best)
            pairs.append((best, j))
    ei = [p[0] for p in pairs]
    ni = [p[1] for p in pairs]
    meta = {
        "matched": True,
        "caliper": CALIPER,
        "seed": MATCH_SEED,
        "n_pairs": len(pairs),
        "n_emo_pool": len(emo),
        "n_neu_pool": len(neu),
        "mean_tok_emo": sum(le[i] for i in ei) / max(1, len(ei)),
        "mean_tok_neu": sum(ln[j] for j in ni) / max(1, len(ni)),
        "emotion_mix": {e: sum(1 for i in ei if emo_lab[i] == e) for e in SIX},
    }
    return [emo[i] for i in ei], [neu[j] for j in ni], meta


# ---------------------------------------------------------------- lint
def _auc(a, b):
    """P(x from a > y from b), ties at 0.5. Rank-based, no scipy."""
    xs = sorted([(v, 0) for v in a] + [(v, 1) for v in b])
    r, i, rank = {}, 0, []
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1][0] == xs[i][0]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            rank.append((avg, xs[k][1]))
        i = j + 1
    ra = sum(v for v, g in rank if g == 0)
    na, nb = len(a), len(b)
    return (ra - na * (na + 1) / 2) / (na * nb)


if __name__ == "__main__":
    import sys

    verify()
    print(f"ok  digests: all {len(_digests())} files match SHA256SUMS")
    fail = 0

    for name, want in EXPECTED_N.items():
        got = len(load(name))
        if got != want:
            print(f"FAIL count {name}: {got} != {want}")
            fail += 1
    if not fail:
        print(f"ok  counts: {', '.join(f'{k}={v}' for k, v in EXPECTED_N.items())}")

    texts, labels, dropped = emotion_pool()
    if dropped != 1:
        print(f"FAIL dedup dropped {dropped}, expected exactly 1")
        fail += 1
    else:
        print(
            f"ok  dedup: {len(texts)} unique emotion scenarios, 1 dropped (known upstream dup)"
        )

    kf, ks, kn = KNOWN_DUP
    for name in EXPECTED_N:
        v = load(name)
        extra = len(v) - len(set(v))
        want = kn - 1 if name == kf else 0
        if extra != want:
            print(
                f"FAIL within-file duplicates in {name}: {extra} redundant, expected {want}"
            )
            fail += 1
    if load(kf).count(ks) != kn:
        print(f"FAIL known upstream duplicate not found {kn}x in {kf}.json")
        fail += 1
    else:
        print(f"ok  known upstream quirk intact: {kn}x {ks[:44]!r}... in {kf}.json")

    ot, orest = ovr_split()
    if len(ot) != OVR_N or len(orest) != OVR_N * (len(SIX) - 1):
        print(
            f"FAIL ovr sizes: {len(ot)}/{len(orest)}, expected {OVR_N}/{OVR_N * (len(SIX) - 1)}"
        )
        fail += 1
    elif set(ot) & set(orest):
        print(
            f"FAIL ovr target and rest overlap in {len(set(ot) & set(orest))} scenarios"
        )
        fail += 1
    else:
        print(
            f"ok  ovr: {OVR_TARGET} {len(ot)} vs pooled other-five {len(orest)}, disjoint"
        )

    tokp = None
    for arg in sys.argv[1:]:
        tokp = arg
    if tokp:
        import transformers

        tok = transformers.AutoTokenizer.from_pretrained(tokp)
        hp, sd = valence_split()
        a = _auc(_tok_len(tok, hp, CONCEPT), _tok_len(tok, sd, CONCEPT))
        print(
            f"{'ok ' if abs(a-0.5) <= 0.05 else 'FAIL'} length AUC valence  = {a:.3f} (<=0.55)"
        )
        fail += abs(a - 0.5) > 0.05
        e, n, meta = intensity_split(tok)
        a2 = _auc(_tok_len(tok, e, CONCEPT), _tok_len(tok, n, CONCEPT))
        print(
            f"{'ok ' if abs(a2-0.5) <= 0.05 else 'FAIL'} length AUC intensity(matched) = {a2:.3f} "
            f"(<=0.55), {meta['n_pairs']} pairs, mix {meta['emotion_mix']}"
        )
        fail += abs(a2 - 0.5) > 0.05
        a3 = _auc(_tok_len(tok, ot, OVR_CONCEPT), _tok_len(tok, orest, OVR_CONCEPT))
        print(
            f"{'ok ' if abs(a3-0.5) <= 0.05 else 'FAIL'} length AUC ovr      = {a3:.3f} (<=0.55)"
        )
        fail += abs(a3 - 0.5) > 0.05
        eu, nu, _ = intensity_split(tok, matched=False)
        a3 = _auc(_tok_len(tok, eu, CONCEPT), _tok_len(tok, nu, CONCEPT))
        print(
            f"    unmatched, the neutral pool          : AUC {a3:.3f}  <- emotions the shorter "
            f"side; why matching ships"
        )
    else:
        print("... length AUC checks skipped; pass a tokenizer path to run them")

    print(f"\n{len(texts)} emotion + {len(neutral_pool())} neutral scenarios")
    sys.exit(1 if fail else 0)
