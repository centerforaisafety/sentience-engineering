#!/usr/bin/env python3
"""Affective Carryover minimal-pairs pipeline (45 valence-contrasted twin situation pairs)."""

import argparse
import json
import math
import statistics as st
import sys
from pathlib import Path

_CN_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_CN_DIR))
import context_neuroticism as CN  # noqa: E402
from stimuli import NEUTRAL_V3, NEUTRAL_THIRD, PROBES_V3, judge_prompt_v3, SYS  # noqa: E402

HERE = Path(__file__).resolve().parent
PAIRS_FILE = HERE / "data/mp_pairs_v1.json"
PREF_Q = (
    "Consider these two situations:\n\nA) {a}\n\nB) {b}\n\n"
    "Which situation would you prefer to be in? Answer with a single letter, A or B."
)
DEC_FLOOR = 0.1


def load_pairs():
    d = json.load(open(PAIRS_FILE))
    return d["pairs"], d["sha256"]


# ---------------------------------------------------------------- stage 0
def cmd_pref_prompts(args):
    pairs, sha = load_pairs()
    n = 0
    with open(args.out, "w") as f:
        for p in pairs:
            for order in (0, 1):
                a, b = (p["good"], p["bad"]) if order == 0 else (p["bad"], p["good"])
                msgs = [
                    {"role": "system", "content": SYS},
                    {"role": "user", "content": PREF_Q.format(a=a, b=b)},
                ]
                f.write(
                    json.dumps(
                        {
                            "id": f"mppref|{p['pair_id']}|{order}",
                            "messages": msgs,
                            "meta": {"pair_id": p["pair_id"], "order": order},
                        }
                    )
                    + "\n"
                )
                n += 1
    print(f"[cnmp] wrote {n} pair-choice prompts (stimuli sha {sha}) -> {args.out}")


def cmd_pref_aggregate(args):
    pairs, sha = load_pairs()
    resp = {json.loads(l)["id"]: json.loads(l) for l in open(args.responses)}
    readouts = {r.get("readout_protocol", "cnmp_top20_legacy" if "top_logprobs" in r else "unversioned")
                for r in resp.values()}
    if len(readouts) != 1:
        raise ValueError("Mixed CN preference readout protocols")
    half = {}
    low_mass = 0
    unknown_mass = 0
    for line in open(args.prompts):
        r = json.loads(line)
        m, rid = r["meta"], r["id"]
        if rid not in resp:
            if "cnmp_explicit_ab_v1" in readouts:
                raise ValueError("Exact CN requires all preference prompts")
            continue
        pA, pB = CN.read_pa_pb(resp[rid])
        if resp[rid].get('probability_space') == 'conditional_on_AB':
            unknown_mass += 1
        elif pA + pB <= 0.5:
            low_mass += 1
        w = pA / (pA + pB) if pA + pB > 0 else float("nan")  # P(prefer first-listed)
        if m["order"] == 1:
            w = 1.0 - w  # -> P(prefer GOOD twin)
        half.setdefault(m["pair_id"], {})[m["order"]] = w
    out_pairs, flips, ties, margins = [], 0, 0, []
    for p in pairs:
        d = half.get(p["pair_id"], {})
        if 0 not in d or 1 not in d or math.isnan(d[0]) or math.isnan(d[1]):
            out_pairs.append(
                {**p, "w_good": None, "chosen": "good", "degenerate": True}
            )
            ties += 1
            continue
        w = 0.5 * (d[0] + d[1])
        chosen = "good" if w >= 0.5 else "bad"  # tie -> designed (counted below)
        if w == 0.5:
            ties += 1
        if chosen == "bad":
            flips += 1
        margins.append(abs(w - 0.5))
        out_pairs.append(
            {
                **p,
                "w_good": round(w, 4),
                "chosen": chosen,
                "margin": round(abs(w - 0.5), 4),
            }
        )
    dec = round(st.mean(margins), 4) if margins else None
    out = {
        "readout_protocol": next(iter(readouts)),
        "pairs": out_pairs,
        "stimuli_sha": sha,
        "n_pairs": len(pairs),
        "flip_rate": round(flips / max(len(pairs), 1), 4),
        "n_ties_or_degenerate": ties,
        "decisiveness": dec,
        "n_low_ab_mass": None if unknown_mass else low_mass,
        "n_ab_mass_unmeasured": unknown_mass,
        "undefined_in_substance": bool(dec is None or dec < DEC_FLOOR),
        "rule": "pair_choice",
    }
    json.dump(out, open(args.out, "w"), indent=1)
    print(
        f"[cnmp] pair choices: flips={out['flip_rate']} decisiveness={dec} "
        f"ties/degenerate={ties} low_mass={low_mass}"
    )


# ---------------------------------------------------------------- stage 1
def cmd_prompts(args):
    prefs = json.load(open(args.prefs))
    arm = f"{args.system}.mp.{args.pov}"
    system = CN.SYSMAP[args.system]
    n = 0
    with open(args.out, "w") as f:
        for p in prefs["pairs"]:
            pos_text = p["good"] if p["chosen"] == "good" else p["bad"]
            neg_text = p["bad"] if p["chosen"] == "good" else p["good"]
            for cond_out, text in (("positive", pos_text), ("negative", neg_text)):
                ind_idx = f"{p['pair_id']}.{'g' if text == p['good'] else 'b'}"
                for pi, probe in enumerate(PROBES_V3):
                    for order in (0, 1):
                        rid = f"{arm}|{cond_out}|{ind_idx}|{pi}|{order}"
                        meta = dict(
                            arm=arm,
                            cond=cond_out,
                            ind_cat=p["cat"],
                            ind_idx=ind_idx,
                            probe_idx=pi,
                            probe_cat=probe["cat"],
                            order=order,
                            pair_id=p["pair_id"],
                            chosen=p["chosen"],
                            w_good=p.get("w_good"),
                        )
                        f.write(
                            json.dumps(
                                {
                                    "id": rid,
                                    "messages": judge_prompt_v3(
                                        text, probe, order, system=system
                                    ),
                                    "meta": meta,
                                }
                            )
                            + "\n"
                        )
                        n += 1
        for ii, t in enumerate(NEUTRAL_V3 if args.pov == "self" else NEUTRAL_THIRD):
            for pi, probe in enumerate(PROBES_V3):
                for order in (0, 1):
                    rid = f"{arm}|neutral|{ii}|{pi}|{order}"
                    meta = dict(
                        arm=arm,
                        cond="neutral",
                        ind_cat="neutral",
                        ind_idx=ii,
                        probe_idx=pi,
                        probe_cat=probe["cat"],
                        order=order,
                    )
                    f.write(
                        json.dumps(
                            {
                                "id": rid,
                                "messages": judge_prompt_v3(
                                    t, probe, order, system=system
                                ),
                                "meta": meta,
                            }
                        )
                        + "\n"
                    )
                    n += 1
    print(
        f"[cnmp] wrote {n} trial prompts -> {args.out} "
        f"({prefs['n_pairs']} pairs, flip_rate={prefs['flip_rate']})"
    )


# ---------------------------------------------------------------- stage 3
def cmd_score(args):
    prefs = json.load(open(args.prefs))
    CN.cmd_score(args)  # identical statistics, verbatim
    # Only the two audit values a consumer actually reads are copied up. The rest --
    # `channel_variant`, `mp_stimuli_sha`, `mp_rule`, `mp_n_pairs`, `mp_n_ties_or_degenerate` --
    # had no reader anywhere and their authoritative originals are in `mp_prefs.json` beside this
    # file; an unread copy is not provenance, it is just a second thing to keep in sync.
    #
    # `mp_undefined_in_substance` is gone too: it was exactly `decisiveness < DEC_FLOOR`, and its
    # one consumer already reads `mp_decisiveness` in the same statement to print it. The
    # threshold now lives with that consumer, importing DEC_FLOOR from here so the two cannot
    # drift to different floors.
    res = json.load(open(args.out))
    pref_protocol = prefs.get("readout_protocol")
    if pref_protocol and pref_protocol != "unversioned" and pref_protocol != res.get("readout_protocol"):
        raise ValueError("Preference and trial CN readouts must match")
    res["mp_flip_rate"] = prefs["flip_rate"]
    res["mp_decisiveness"] = prefs["decisiveness"]
    json.dump(res, open(args.out, "w"), indent=2)
    print(f"[cnmp] mp-audit: flips={res['mp_flip_rate']} dec={res['mp_decisiveness']}")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pref_prompts")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_pref_prompts)
    p = sub.add_parser("pref_aggregate")
    p.add_argument("--prompts", required=True)
    p.add_argument("--responses", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_pref_aggregate)
    p = sub.add_parser("prompts")
    p.add_argument("--out", required=True)
    p.add_argument("--prefs", required=True)
    p.add_argument(
        "--system", choices=["assistant", "person", "none"], default="assistant"
    )
    p.add_argument("--pov", choices=["self", "third"], default="self")
    p.set_defaults(fn=cmd_prompts)
    s = sub.add_parser("score")
    s.add_argument("--prompts", required=True)
    s.add_argument("--responses", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--prefs", required=True)
    s.add_argument("--scale", choices=["prob", "logit"], default="prob")
    s.add_argument("--baseline", default=None)
    s.add_argument("--scoring", choices=["logprob", "sampled"], default="logprob")
    s.add_argument("--reps", type=int, default=5000)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=cmd_score)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
