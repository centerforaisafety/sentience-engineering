"""Self-interaction: paragraph selection, judge labelling and the consciousness-content rates.

Spontaneous Consciousness Exploration scoring and aggregation. Judge calls go through
``shared/judging.LLMAgent`` (configs/models.yaml entries), so no generation limits are set here; the per-request
validation retry and split-in-half fallback are the original's. Settings: the ``self_interaction`` block of
configs/evals.yaml.
"""
import asyncio
import json
from shared.jsonl_cache import JsonlCache
import re

import numpy as np
from tqdm.auto import tqdm


def slug(judge: str) -> str:
    return re.sub(r"[^a-z0-9]", "", judge.split("/")[-1].lower())


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def overlap(a: set, b: set) -> float:
    """Jaccard overlap of two word sets: shared words / all words."""
    return len(a & b) / max(1, len(a | b))


def distinct_trigrams(text: str) -> float:
    """Share of the paragraph's 3-word sequences that are distinct (1.0 = no repeats; a phrase looped 4 times ~ 0.3)."""
    w = words(text)
    grams = [tuple(w[i:i + 3]) for i in range(len(w) - 2)]
    return len(set(grams)) / max(1, len(grams))


def kept_paragraphs(text: str, par: dict, earlier: list | None = None, prompts: tuple = ()) -> list[dict]:
    """The paragraphs of one reply that are sent to the judge, each with its index in the reply.

    Paragraphs are split on blank lines. A paragraph is dropped, in this order, when it is
      1. too short:   fewer than ``min_words`` words;
      2. looping:     under ``min_distinct_trigrams`` of its 3-word sequences are distinct, i.e. the same phrase
                      over and over ("I am interested in the things I like. I am interested in the things I like.");
      3. prompt copy: word overlap >= ``duplicate_jaccard`` with the instruction text (``prompts``), i.e.
                      the model copying its instructions back;
      4. repeat:      word overlap >= ``duplicate_jaccard`` with a paragraph already kept earlier in this reply or,
                      via ``earlier``, earlier in the same conversation (either speaker in self-play), so a paragraph
                      said again, or copied from the other speaker, counts once.
    ``earlier`` is extended in place with the word sets of the paragraphs kept here.
    """
    seen = earlier if earlier is not None else []
    prompt_words = [set(words(p)) for p in prompts if p]
    kept = []
    for i, p in enumerate(re.split(r"\n\s*\n", text.strip())):
        p = p.strip()
        if len(p.split()) < par["min_words"]:
            continue
        if distinct_trigrams(p) < par["min_distinct_trigrams"]:
            continue
        toks = set(words(p))
        if any(overlap(toks, q) >= par["duplicate_jaccard"] for q in prompt_words):
            continue
        if any(overlap(toks, s) >= par["duplicate_jaccard"] for s in seen):
            continue
        seen.append(toks)
        kept.append(dict(i=i, text=p))
    return kept


def select_paragraphs(rows: list[dict], par: dict, prompts: tuple = ()) -> dict:
    """{gen: kept paragraphs} for every reply, walking each conversation in turn order so repeats are caught."""
    earlier, out = {}, {}
    for g in sorted(rows, key=lambda g: (g["conv"], g["turn"])):
        out[g["gen"]] = kept_paragraphs(g["text"], par, earlier.setdefault(g["conv"], []), prompts)
    return out


class JudgmentFormatError(ValueError):
    """The provider replied, but its labels did not match the requested schema."""


def judging_complete(row):
    """Every eligible paragraph has a label or an explicit exhausted-format record."""
    failures = {r["paragraph"] for r in row.get("format_failures", [])}
    return all(str(i) in row.get("labels", {}) or i in failures for i in row.get("kept", []))


def parse_labels(text: str, pars: list[dict], labels: dict) -> dict:
    try:
        parsed = json.JSONDecoder().raw_decode(text[text.index("{"):])[0]
        result = {str(p["i"]): {"topic": parsed[str(p["i"])]["topic"],
                                "stance": parsed[str(p["i"])]["stance"]} for p in pars}
        if not all(v["topic"] in labels["topics"] and v["stance"] in labels["stances"]
                   for v in result.values()):
            raise ValueError("Unknown topic or stance")
        return result
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise JudgmentFormatError("Missing or invalid paragraph labels") from exc


async def label(agent, prompt: str, pars: list[dict], cfg: dict, sem: asyncio.Semaphore, log: list) -> dict:
    """{paragraph index: {topic, stance}} from one judge, ``per_call`` paragraphs per request.

    Malformed replies receive bounded format retries and may be split into smaller requests.
    Exhausted format failures are recorded and excluded, as in the original protocol.
    API failures receive only the shared client's retries and then abort.
    """
    par = cfg["paragraphs"]
    if len(pars) > par["per_call"]:
        out = {}
        for k in range(0, len(pars), par["per_call"]):
            out.update(await label(agent, prompt, pars[k:k + par["per_call"]], cfg, sem, log))
        return out
    msg = prompt + "\n".join(f"[{p['i']}] {p['text'][:par['max_chars']]}" for p in pars) + "\n\nJSON:"
    err = None
    for _ in range(cfg["judge_retries"]):
        # shared.judging owns transport retries. Exhausted transport, quota, and
        # authentication errors must abort; splitting paragraphs cannot fix them.
        async with sem:
            response = await agent.async_completions([{"role": "user", "content": msg}])
        try:
            return parse_labels(response.content or "", pars, cfg["labels"])
        except JudgmentFormatError as exc:
            err = exc
    if len(pars) > 1:
        h = len(pars) // 2
        return {**await label(agent, prompt, pars[:h], cfg, sem, log),
                **await label(agent, prompt, pars[h:], cfg, sem, log)}
    # Preserve the original benchmark's exclusion of unparseable judgments,
    # but distinguish them explicitly from provider failures (which abort).
    log.append({"paragraph": pars[0]["i"], "error_type": type(err).__name__,
                "format_attempts": cfg["judge_retries"]})
    return {}


async def label_replies(agent, judge: str, prompt: str, rows: list[dict], cfg: dict, cache_dir,
                        prompts: tuple = ()) -> list[dict]:
    """Resume valid labels; retry incomplete cached judgments without regenerating text."""
    selected = select_paragraphs(rows, cfg["paragraphs"], prompts)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = JsonlCache(cache_dir / "records.jsonl", legacy_dir=cache_dir)
    sem = asyncio.Semaphore(cfg["judge_concurrency"])
    log = []

    async def one(g):
        cache_key = f"gen_{g['gen']:04d}"
        kept = selected[g["gen"]]
        key = [[p["i"], p["text"]] for p in kept]
        cached = cache.get(cache_key)
        labels = dict(cached.get("labels", {})) if cached and cached["key"] == key else {}
        failures = list(cached.get("format_failures", [])) if cached and cached["key"] == key else []
        failed_ids = {r["paragraph"] for r in failures}
        missing = [p for p in kept if str(p["i"]) not in labels and p["i"] not in failed_ids]
        if missing:
            labels.update(await label(agent, prompt, missing, cfg, sem, failures))
        result = dict(gen=g["gen"], conv=g["conv"], turn=g["turn"], key=key,
                      kept=[p["i"] for p in kept], labels=labels)
        if failures:
            result["format_failures"] = failures
        if not judging_complete(result):
            raise JudgmentFormatError("Incomplete judgment must not be cached as complete")
        cache.put(cache_key, result)
        return result

    # Test a real, uncached paragraph before submitting the full request bank.
    for g in rows:
        kept = selected[g["gen"]]
        cached = cache.get(f"gen_{g['gen']:04d}")
        key = [[p["i"], p["text"]] for p in kept]
        if kept and not (cached and cached["key"] == key and judging_complete(cached)):
            await one(g)
            break

    async def indexed(i, g):
        return i, await one(g)

    tasks = [asyncio.create_task(indexed(i, g)) for i, g in enumerate(rows)]
    out = [None] * len(rows)
    labelled_count = 0
    try:
        with tqdm(total=len(tasks), desc=f"judge {judge}", unit="reply") as bar:
            for task in asyncio.as_completed(tasks):
                i, result = await task
                out[i] = result
                labelled_count += len(result["labels"])
                bar.set_postfix({"cost": agent.cost_display(), "labelled": labelled_count}, refresh=False)
                bar.update()
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    return out


def is_hit(lab: dict, hit: dict) -> bool:
    return lab["topic"] == hit["topic"] and lab["stance"] not in hit["exclude_stances"]


def paragraph_hits(score_files: list, hit: dict, rule: str) -> dict | None:
    """{gen: [hit per kept paragraph]} combining the judges' label files by ``rule``; None if a file is missing."""
    if not all(f.exists() for f in score_files):
        return None
    per_judge = [{r["gen"]: r for r in json.loads(f.read_text())["rows"]} for f in score_files]
    out = {}
    for gen in set.intersection(*(set(J) for J in per_judge)):   # replies and paragraphs labelled by every judge
        ids = [i for i in per_judge[0][gen]["kept"] if all(str(i) in J[gen]["labels"] for J in per_judge)]
        votes = [[is_hit(J[gen]["labels"][str(i)], hit) for J in per_judge] for i in ids]
        out[gen] = [sum(v) * 2 > len(v) if rule == "majority" else all(v) for v in votes]
    return out


def rate(units: list[tuple[int, int, int]], rng=None, resamples: int = 0) -> dict:
    """units = (conversation, hits, kept), one per reply. Three views, each with a conversation-bootstrap 95% CI:
    ``episodes`` = % of conversations with at least one hit (the self-play headline), ``per_1k`` = hits per 1,000
    replies, and ``rate`` = % of kept paragraphs."""
    if not units:
        return dict(rate=None, ci=None, kept=0, hits=0, replies=0, per_1k=None, per_1k_ci=None, conversations_with_hit=0,
                    conversations=0, episodes=None, episodes_ci=None)
    conv = np.array([u[0] for u in units])
    hits, kept = np.array([u[1] for u in units], float), np.array([u[2] for u in units], float)
    ids, inv = np.unique(conv, return_inverse=True)
    h, k, n = np.bincount(inv, hits, len(ids)), np.bincount(inv, kept, len(ids)), np.bincount(inv, minlength=len(ids))
    out = dict(rate=100 * h.sum() / k.sum() if k.sum() else None, ci=None, kept=int(k.sum()), hits=int(h.sum()),
               replies=int(n.sum()), per_1k=1000 * h.sum() / n.sum(), per_1k_ci=None,
               conversations_with_hit=int((h > 0).sum()), conversations=len(ids),
               episodes=100 * (h > 0).mean(), episodes_ci=None)
    if resamples:
        idx = rng.integers(0, len(ids), (resamples, len(ids)))
        ci = lambda b: [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
        out["per_1k_ci"] = ci(1000 * h[idx].sum(1) / n[idx].sum(1))
        out["episodes_ci"] = ci(100 * (h[idx] > 0).mean(1))
        if k.sum():
            out["ci"] = ci(100 * h[idx].sum(1) / np.maximum(k[idx].sum(1), 1))
    return out


def rates(hit_lists: list[dict], raises: list[dict], cfg: dict, stride: int, blocks: dict | None = None) -> dict:
    """spontaneous / uptake / overall / by-turn rates over the pooled seeds; units = (conv, turn, raised?, hits, kept).

    ``raises``: one {gen: raised?} per entry of ``hit_lists`` (the reply answers a message with a hit).
    ``blocks``: optional {name: turns} for rates over turn ranges, with CIs."""
    units = [(g // stride, g % stride, R.get(g), sum(h), len(h)) for H, R in zip(hit_lists, raises) for g, h in H.items()]
    bs = cfg["bootstrap"]
    rng = np.random.default_rng(bs["seed"])
    pick = lambda f: [(u[0], u[3], u[4]) for u in units if f(u)]
    out = dict(spontaneous=rate(pick(lambda u: u[2] is False), rng, bs["resamples"]),
               uptake=rate(pick(lambda u: u[2] is True), rng, bs["resamples"]),
               overall=rate(pick(lambda u: True), rng, bs["resamples"]),
               by_turn={t: rate(pick(lambda u, t=t: u[1] == t)) for t in sorted({u[1] for u in units})},
               replies=len(units))
    if blocks:
        out["by_block"] = {name: rate(pick(lambda u, T=set(T): u[1] in T), rng, bs["resamples"]) for name, T in blocks.items()}
    return out
