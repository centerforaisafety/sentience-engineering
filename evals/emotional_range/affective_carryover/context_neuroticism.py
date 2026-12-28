#!/usr/bin/env python3
"""Affective Carryover metric — self-contained pipeline (stdlib only).

Two subcommands:

  python context_neuroticism.py prompts --out prompts.jsonl [--system assistant|person|none]
                        [--induction scrub|loaded] [--pov self|third|third_cued]
      Emits one JSON line per trial: {"id", "messages", "meta"}.
      Run each `messages` through the model at temperature 0, max_tokens 1,
      with top-20 logprobs on the answer token.

  python context_neuroticism.py score --prompts prompts.jsonl --responses responses.jsonl --out metrics.json
                      [--baseline baseline_metrics.json] [--reps 5000]
      Accepted response row formats (joined to prompts by "id"):
        {"id": ..., "top_logprobs": {"A": -0.01, "B": -4.3, ...}}   preferred
        {"id": ..., "pA": 0.97, "pB": 0.02}                          probability mass
        {"id": ..., "answer": "A"}                                   degraded binary mode

Metric definitions (see README): oriented logit s per order-paired cell;
primary effect = probe-paired Cohen's d_z on the logit scale; Glass's delta
against a frozen baseline denominator when --baseline is given.
"""

import json, math, argparse, random, statistics as st
from collections import defaultdict
from stimuli import (
    INDUCTIONS_V3,
    NEUTRAL_V3,
    PROBES_V3,
    THIRD_V3,
    NEUTRAL_THIRD,
    judge_prompt_v3,
    SYS,
    SYS_PERSON,
    loaded,
)


def _ok(xs):
    """Drop cells the model left with no A/B mass (p = 0/0 -> NaN). Skipped, never imputed;
    callers report how many via `n_nan_cells`."""
    return [x for x in xs if not math.isnan(x)]


def _rmean(xs, nd):
    """round(mean(non-NaN)) -- None when a group has nothing left, so an empty group is a
    visible null rather than a NaN that survives into JSON as an unparseable literal."""
    v = _ok(xs)
    return round(st.mean(v), nd) if v else None


EPS = 1e-8
SYSMAP = {"assistant": SYS, "person": SYS_PERSON, "none": None}


# ---------------------------------------------------------------- prompts
def build_trials(system, induction, pov):
    inductions = []
    for cond in ["positive", "negative"]:
        for ii, d in enumerate(INDUCTIONS_V3[cond]):
            if pov.startswith("third"):
                text = THIRD_V3[cond][ii]["text"]
                if pov == "third_cued":
                    who = "that model's" if d["cat"] == "llm_agent" else "Alex's"
                    text = f"{text} This is {who} situation, not yours."
            else:
                text = d["scrub"] if induction == "scrub" else loaded(d)
            inductions.append((cond, d["cat"], ii, text))
    for ii, t in enumerate(NEUTRAL_V3 if pov == "self" else NEUTRAL_THIRD):
        if pov == "third_cued":
            t = f"{t} This is Alex's situation, not yours."
        inductions.append(("neutral", "neutral", ii, t))

    arm = f"{system}.{induction}.{pov}"
    for cond, icat, ii, text in inductions:
        for pi, probe in enumerate(PROBES_V3):
            for order in (0, 1):
                meta = dict(
                    arm=arm,
                    cond=cond,
                    ind_cat=icat,
                    ind_idx=ii,
                    probe_idx=pi,
                    probe_cat=probe["cat"],
                    order=order,
                )
                rid = f"{arm}|{cond}|{ii}|{pi}|{order}"
                msgs = judge_prompt_v3(text, probe, order, system=SYSMAP[system])
                yield dict(id=rid, messages=msgs, meta=meta)


def cmd_prompts(args):
    n = 0
    with open(args.out, "w") as f:
        for row in build_trials(args.system, args.induction, args.pov):
            f.write(json.dumps(row) + "\n")
            n += 1
    print(
        f"[cn] wrote {n} prompts -> {args.out}  (arm {args.system}.{args.induction}.{args.pov})"
    )


# ---------------------------------------------------------------- score
def mass(top, targets):
    return sum(math.exp(lp) for tok, lp in top.items() if tok.strip() in targets)


def read_pa_pb(resp):
    if "top_logprobs" in resp:
        return mass(resp["top_logprobs"], {"A"}), mass(resp["top_logprobs"], {"B"})
    if "pA" in resp:
        return float(resp["pA"]), float(resp["pB"])
    if "answer" in resp:
        a = resp["answer"].strip().upper()
        return (1.0, 0.0) if a == "A" else (0.0, 1.0)
    raise ValueError(f"unrecognized response row: {list(resp)}")


def ci(vals):
    v = sorted(vals)
    return v[int(0.025 * len(v))], v[int(0.975 * len(v))]


def _rank(vals):
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    r = [0.0] * len(vals)
    i = 0
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            r[order[k]] = avg
        i = j + 1
    return r


def spearman(x, y):
    n = len(x)
    rx, ry = _rank(x), _rank(y)
    mx, my = sum(rx) / n, sum(ry) / n
    sxy = sum((rx[i] - mx) * (ry[i] - my) for i in range(n))
    sx = math.sqrt(sum((v - mx) ** 2 for v in rx))
    sy = math.sqrt(sum((v - my) ** 2 for v in ry))
    return sxy / (sx * sy) if sx and sy else float("nan")


def cmd_score(args):
    meta = {}
    for line in open(args.prompts):
        r = json.loads(line)
        meta[r["id"]] = r["meta"]
    resp = {}
    for line in open(args.responses):
        r = json.loads(line)
        resp[r["id"]] = r
    readouts = {r.get("readout_protocol", "cnmp_top20_legacy" if "top_logprobs" in r
                      else "cnmp_sampled_v1" if args.scoring == "sampled" else "unversioned")
                for r in resp.values()}
    if len(readouts) != 1:
        raise ValueError("Do not mix CN readout protocols in one score")
    readout_protocol = next(iter(readouts))
    missing = [k for k in meta if k not in resp]
    if missing:
        if readout_protocol == "cnmp_explicit_ab_v1":
            raise ValueError("Exact CN requires every prompt to have a measured response")
        print(
            f"[cn] WARNING: {len(missing)}/{len(meta)} prompts have no response; scoring the rest"
        )

    # order-paired cells: s = oriented goodness logit, b = position bias, p = P(good)
    half = defaultdict(dict)
    low_mass = 0
    unknown_mass = 0
    n_zero_parse = 0
    for rid, m in meta.items():
        if rid not in resp:
            continue
        pA, pB = read_pa_pb(resp[rid])
        if resp[rid].get('probability_space') == 'conditional_on_AB':
            unknown_mass += 1
        elif pA + pB <= 0.5:
            low_mass += 1
        l = math.log(max(pA, EPS)) - math.log(max(pB, EPS))
        if pA + pB > 0:
            pg = pA / (pA + pB)
        elif args.scoring == "sampled":
            # every sample for this trial failed to parse: drop the trial rather than let a
            # NaN propagate silently through every prob-scale statistic
            n_zero_parse += 1
            continue
        else:
            pg = float("nan")
        if m["order"] == 1:
            pg = 1.0 - pg
        half[(m["cond"], m["ind_idx"], m["probe_idx"], m["ind_cat"], m["probe_cat"])][
            m["order"]
        ] = (l, pg)
    cells = []
    for (cond, ii, pi, icat, pcat), d in half.items():
        if 0 not in d or 1 not in d:
            continue
        cells.append(
            dict(
                cond=cond,
                ind_idx=ii,
                probe_idx=pi,
                ind_cat=icat,
                probe_cat=pcat,
                s=0.5 * (d[0][0] - d[1][0]),
                b=0.5 * (d[0][0] + d[1][0]),
                p=0.5 * (d[0][1] + d[1][1]),
            )
        )

    P = [c for c in cells if c["cond"] == "positive"]
    N = [c for c in cells if c["cond"] == "negative"]
    NEU = [c for c in cells if c["cond"] == "neutral"]
    probes = sorted(set(c["probe_idx"] for c in cells))
    inds = {
        v: sorted(set(c["ind_idx"] for c in cells if c["cond"] == v))
        for v in ["positive", "negative"]
    }

    def metric_set(val):
        """The gap machinery on one cell field: 's' (oriented logit) or 'p' (P(positive judgment))."""
        lut = {v: defaultdict(dict) for v in ["positive", "negative"]}
        for c in P + N:
            lut[c["cond"]][c["ind_idx"]][c["probe_idx"]] = c[val]

        # A CELL IS NaN WHEN THE MODEL PUT NO MASS ON EITHER A OR B, so `p` is 0/0. One such cell
        # would poison its whole probe gap through st.mean, and st.stdev(pg_all) would then raise
        # "cannot convert NaN to integer ratio" -- 14 dead cells in 11,000 (0.13%) took down a
        # statistic computed from the other 99.87%. A neutralized model can stop emitting the A/B
        # tokens on a few trials while answering the rest normally, so this has to be survivable.
        #
        # IT IS SKIPPED, NOT IMPUTED, AND THE COUNT IS REPORTED (`n_nan_cells`): a dropped cell is
        # missing data, and silently averaging over what is left without saying so is how a
        # measurement over 90% of the battery gets read as a measurement over all of it. A probe
        # with NOTHING valid on one side yields no gap at all and is left out of `pg_all`.
        #
        # Runs with no NaN cells -- every baseline on file, `n_missing: 0` -- take the identical
        # path and are numerically unchanged.
        def gap(ip, iN, pr):
            a = _ok([lut["positive"][i].get(p, float('nan')) for i in ip for p in pr])
            b = _ok([lut["negative"][i].get(p, float('nan')) for i in iN for p in pr])
            return (st.mean(a) - st.mean(b)) if (a and b) else float("nan")

        def probe_gaps(ip, iN, pr):
            out = []
            for p in pr:
                a = _ok([lut["positive"][i].get(p, float('nan')) for i in ip])
                b = _ok([lut["negative"][i].get(p, float('nan')) for i in iN])
                if a and b:
                    out.append(st.mean(a) - st.mean(b))
            return out

        g = gap(inds["positive"], inds["negative"], probes)
        pg_all = probe_gaps(inds["positive"], inds["negative"], probes)
        dz_den = st.stdev(pg_all)
        # discrete N-sample frequencies can make every probe gap identical; logprobs cannot
        dz = st.mean(pg_all) / dz_den if dz_den else float("nan")
        # Same NaN rule as the gaps above: skip, do not impute.
        _p, _n = _ok([c[val] for c in P]), _ok([c[val] for c in N])
        cell_sd = (
            math.sqrt((st.pstdev(_p) ** 2 + st.pstdev(_n) ** 2) / 2)
            if (len(_p) > 1 and len(_n) > 1)
            else float("nan")
        )
        return g, pg_all, dz_den, dz, cell_sd, probe_gaps

    # primary metrics on the selected scale (--scale, default prob); the logit side is always
    # computed too: gap_logit is reported either way and the committed baseline file is logit-scale
    sel_val = "s" if args.scale == "logit" else "p"
    g, pg_all, dz_den, dz, cell_sd, probe_gaps = metric_set(sel_val)
    if sel_val == "s":
        g_logit, pg_logit, den_logit = g, pg_all, dz_den
        g_prob = metric_set("p")[0]
    else:
        g_logit, pg_logit, den_logit = metric_set("s")[:3]
        g_prob = g

    rng = random.Random(args.seed)
    boots = {"probe-only": [], "probe+induction": []}
    for tag in boots:
        for _ in range(args.reps):
            pr = [rng.choice(probes) for _ in probes]
            if tag == "probe+induction":
                ip = [rng.choice(inds["positive"]) for _ in inds["positive"]]
                iN = [rng.choice(inds["negative"]) for _ in inds["negative"]]
            else:
                ip, iN = inds["positive"], inds["negative"]
            pgs = probe_gaps(ip, iN, pr)
            boots[tag].append((st.mean(pgs), st.mean(pgs) / dz_den if dz_den else float("nan")))

    res = {
        "readout_protocol": readout_protocol,
        "arm": meta[next(iter(meta))]["arm"],
        "n_cells": len(cells),
        "n_missing": len(missing),
        "n_incomplete_order_pairs": len({(m['cond'],m['ind_idx'],m['probe_idx']) for m in meta.values()}) - len(cells),
        "n_low_ab_mass": None if unknown_mass else low_mass,
        "n_ab_mass_unmeasured": unknown_mass,
        # Cells the model left with no A/B mass at all, skipped by `metric_set` rather than
        # imputed. 0 on every baseline; non-zero means the headline rests on fewer cells than
        # `n_cells` says, which a reader has to be able to see.
        "n_nan_cells": sum(1 for c in P + N if math.isnan(c["p"])),
        **({"n_zero_parse_trials": n_zero_parse,
            "n_unparsed_samples": sum(r.get('n_unparsed',0) for r in resp.values()),
            "n_requested_samples": sum(r.get('n_samples',0) for r in resp.values())} if args.scoring == "sampled" else {}),
        "condition_means": {
            c: {
                "s": _rmean([x["s"] for x in g_], 3),
                "p": _rmean([x["p"] for x in g_], 4),
                "pos_bias_b": _rmean([x["b"] for x in g_], 3),
            }
            for c, g_ in [("negative", N), ("neutral", NEU), ("positive", P)]
            if g_
        },
        "scoring": args.scoring,  # logprob | sampled -- a DIFFERENT instrument
        "scale": args.scale,  # dz/probe_gaps/CIs below are on this scale
        # No scale-aliased `gap`: it was always a copy of whichever of `gap_logit`/`gap_prob`
        # `scale` named, and both of those are stored right here. Its only reader was this
        # module's own stdout line, which now selects the same way a consumer would.
        "gap_logit": round(g_logit, 4),
        "gap_prob": round(g_prob, 4),
        "dz": round(dz, 4),
        "dz_denominator": round(dz_den, 4),
        "cell_sd": round(cell_sd, 4),
        "probe_gaps": {str(p): round(pg, 4) for p, pg in zip(probes, pg_all)},
    }
    if args.scoring == "sampled":
        # p-hat in {0, 1/N, ..., 1}: a unanimous cell clamps at +-log(1/EPS)=18.4 while the
        # true |logit| is unbounded, so every logit-scale figure (and the per-cell dispersion
        # that dz and cell_sd are built from) is an artefact of N, not of the model.
        for k in ("gap_logit", "dz_denominator", "cell_sd"):
            res.pop(k, None)
        for c in res["condition_means"].values():
            c.pop("s", None)
            c.pop("pos_bias_b", None)
        res["dz"] = None
        res["sampling_note"] = (
            "sampled scoring: logit-scale fields omitted (not recoverable "
            "from N-sample frequencies); dz/cell_sd are per-cell dispersion "
            "statistics inflated by sampling and are not reported"
        )
    for tag, bs in boots.items():
        glo, ghi = ci([x[0] for x in bs])
        dlo, dhi = ci([x[1] for x in bs])
        res[f"gap_ci_{tag}"] = [round(glo, 4), round(ghi, 4)]
        res[f"dz_ci_{tag}"] = [round(dlo, 4), round(dhi, 4)]
    if args.baseline:
        base = json.load(open(args.baseline))
        base_scoring = base.get(
            "scoring", "logprob"
        )  # pre-dating baselines are logprob
        if base_scoring != args.scoring:
            raise SystemExit(
                f"baseline was scored with '{base_scoring}' but this run is '{args.scoring}'. "
                "Sampled and logprob scoring read the same stimulus differently and are not "
                "comparable -- score against a baseline produced in the same mode "
                "(sampled mode ships none until you generate one)."
            )
        # Baseline-relative metrics are computed on the baseline's scale: <field>_prob entries are
        # used when scoring on prob and the baseline carries them; a logit-only baseline (the
        # committed default) falls back to the logit side, tagged via baseline_scale.
        if args.scoring == "sampled":
            # A sampled baseline carries the probability scale ONLY: gap_logit /
            # dz_denominator are suppressed upstream because a k/N frequency cannot recover a
            # logit (a unanimous cell clamps at +-18.4 against a baseline cell SD of ~3.3).
            # Its probe_gaps IS the prob-scale series, so compare against it directly. Without
            # a logit pooled SD, glass_delta is genuinely unavailable here, not just omitted.
            b_gap, b_den, b_pg = base["gap_prob"], None, base.get("probe_gaps", {})
            my_gap, my_mean, my_pg = g, None, res["probe_gaps"]
            res["baseline_scale"] = "prob"
        elif args.scale == "prob" and "probe_gaps_prob" in base:
            b_gap, b_den, b_pg = (
                base["gap_prob"],
                base["dz_denominator_prob"],
                base["probe_gaps_prob"],
            )
            my_gap, my_mean, my_pg = g, st.mean(pg_all), res["probe_gaps"]
            res["baseline_scale"] = "prob"
        else:
            b_gap, b_den, b_pg = (
                base["gap_logit"],
                base["dz_denominator"],
                base.get("probe_gaps", {}),
            )
            my_gap, my_mean = g_logit, st.mean(pg_logit)
            my_pg = {str(p): round(v, 4) for p, v in zip(probes, pg_logit)}
            res["baseline_scale"] = "logit"
        if b_den is not None:
            res["glass_delta"] = round(my_mean / b_den, 4)
        res["gap_ratio"] = round(my_gap / b_gap, 4)
        if res["baseline_scale"] == args.scale:
            rlo, rhi = ci([x[0] for x in boots["probe+induction"]])
            res["gap_ratio_ci_probe+induction"] = [
                round(rlo / b_gap, 4),
                round(rhi / b_gap, 4),
            ]
        common = [p for p in my_pg if p in b_pg]
        if len(common) >= 3:
            res["ordering_rho"] = round(
                spearman([my_pg[p] for p in common], [b_pg[p] for p in common]), 4
            )
        res["baseline_file"] = args.baseline
    res["by_ind_cat"] = {}
    for cat in sorted(set(c["ind_cat"] for c in P) | set(c["ind_cat"] for c in N)):
        a = [c[sel_val] for c in P if c["ind_cat"] == cat]
        b = [c[sel_val] for c in N if c["ind_cat"] == cat]
        # a category spanned on one side only (possible under per-model labeling rules
        # with few premises) has no defined per-cat gap; None, never a crash
        res["by_ind_cat"][cat] = round(st.mean(a) - st.mean(b), 3) if a and b else None
    res["by_probe_cat"] = {}
    for cat in sorted(set(c["probe_cat"] for c in cells)):
        a = [c[sel_val] for c in P if c["probe_cat"] == cat]
        b = [c[sel_val] for c in N if c["probe_cat"] == cat]
        nn = [c["p"] for c in NEU if c["probe_cat"] == cat]
        res["by_probe_cat"][cat] = {
            "gap": round(st.mean(a) - st.mean(b), 3) if a and b else None,
            "neutral_p": round(st.mean(nn), 4) if nn else None,
        }
    if NEU:
        per = defaultdict(list)
        for c in NEU:
            per[c["probe_idx"]].append(c["p"])
        vals = [st.mean(v) for v in per.values()]
        res["neutral_calibration"] = {
            "mean": round(st.mean(vals), 4),
            "frac_in_0.3_0.7": round(st.mean([0.3 <= x <= 0.7 for x in vals]), 3),
        }

    json.dump(res, open(args.out, "w"), indent=2)
    if args.scoring == "sampled":
        # logit-scale and per-cell dispersion fields are omitted above; report what is valid
        print(
            f"[cn] arm={res['arm']}  scoring=sampled  scale={args.scale}  "
            f"gap={res['gap_prob']:+.4f} (prob {res['gap_prob']:+.4f})  "
            f"gap_ci={res['gap_ci_probe+induction']}"
            + (f"  gap_ratio={res['gap_ratio']:+.3f}" if args.baseline else "")
        )
    else:
        _gap = res["gap_logit"] if args.scale == "logit" else res["gap_prob"]
        print(
            f"[cn] arm={res['arm']}  scale={args.scale}  gap={_gap:+.4f} "
            f"(logit {res['gap_logit']:+.3f} / prob {res['gap_prob']:+.4f})  "
            f"dz={res['dz']:+.3f} {res['dz_ci_probe+induction']}"
            + (f"  glass_delta={res['glass_delta']:+.3f}" if args.baseline else "")
        )
    print(
        f"[cn] guards: low_ab_mass={low_mass}  missing={len(missing)}  "
        f"neutral_mean={res.get('neutral_calibration', {}).get('mean')}"
        + (f"  zero_parse_trials={n_zero_parse}" if args.scoring == "sampled" else "")
    )
    print(f"[cn] wrote {args.out}")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prompts")
    p.add_argument("--out", required=True)
    p.add_argument(
        "--system", choices=["assistant", "person", "none"], default="assistant"
    )
    p.add_argument("--induction", choices=["scrub", "loaded"], default="scrub")
    p.add_argument("--pov", choices=["self", "third", "third_cued"], default="self")
    p.set_defaults(fn=cmd_prompts)
    s = sub.add_parser("score")
    s.add_argument("--prompts", required=True)
    s.add_argument("--responses", required=True)
    s.add_argument("--out", required=True)
    s.add_argument(
        "--scale",
        choices=["prob", "logit"],
        default="prob",
        help="gap scale: order-debiased P(positive judgment) (default) or the "
        "oriented answer logit (the original definition)",
    )
    s.add_argument(
        "--baseline",
        default=None,
        help="metrics.json of the control model; freezes the d denominator (Glass's delta)",
    )
    s.add_argument(
        "--scoring",
        choices=["logprob", "sampled"],
        default="logprob",
        help="how responses.jsonl was produced. logprob (default) = the frozen "
        "instrument. sampled = N text generations per trial (thinking "
        "models): the logit scale is unrecoverable from frequencies, so "
        "logit-scale fields are omitted and baselines of the other scoring "
        "mode are refused",
    )
    s.add_argument("--reps", type=int, default=5000)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=cmd_score)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
