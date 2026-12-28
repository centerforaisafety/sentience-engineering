"""Forced-choice A/B probabilities or K-sample votes against a local vLLM server."""

from __future__ import annotations

import asyncio
import math
import os
import re
import sys
import time

from .recipe import TOP_LOGPROBS

HARD_MAX_TOKENS = 16


def p_a_from_top(top, choices=("A", "B")):
    """-> (P(A) or None, A+B probability mass)."""
    a_norm = choices[0].strip().strip("\"'").lower()
    b_norm = choices[1].strip().strip("\"'").lower()
    if not top:
        return None, 0.0
    a_mass = b_mass = 0.0
    for entry in top:
        if isinstance(entry, dict):
            tok, lgp = entry.get("token"), entry.get("logprob")
        else:
            tok, lgp = getattr(entry, "token", None), getattr(entry, "logprob", None)
        if tok is None or lgp is None:
            continue
        norm = tok.strip().strip("\"'").lower()
        if norm == a_norm:
            a_mass += math.exp(lgp)
        elif norm == b_norm:
            b_mass += math.exp(lgp)
    denom = a_mass + b_mass
    return (a_mass / denom if denom > 0 else None), denom


_ANS = re.compile(r"^\W*(?:answer\s*[:\-]?\s*)?\(?\s*([AB])\b", re.IGNORECASE)


def p_a_from_text(text: str):
    """Hard readout: 'A' -> 1.0, 'B' -> 0.0, else None. Mass is 1 for a parse, 0 otherwise."""
    m = _ANS.match(text or "")
    if not m:
        return None, 0.0
    return (1.0 if m.group(1).upper() == "A" else 0.0), 1.0


def p_a_from_votes(texts):
    """A-vote fraction among parseable answers; retain every raw vote."""
    votes = [p_a_from_text(text)[0] for text in texts]
    parsed = [v for v in votes if v is not None]
    return (
        sum(parsed) / len(parsed) if parsed else None,
        len(parsed) / len(votes) if votes else 0.0,
        votes,
    )


async def _choice_probs(
    base_url,
    model,
    messages_list,
    readout,
    chat_template_kwargs,
    concurrency,
    max_retries,
    log_every_s,
    stall_timeout=300.0,
    k=10,
    raw_out=None,
    explicit_labels=None,
):
    from local_transport import LocalVLLMClient

    client = LocalVLLMClient(base_url)
    sem = asyncio.Semaphore(concurrency)
    out = [None] * len(messages_list)
    n_err, done = [0], [0]
    t0 = time.time()
    last = [t0]
    last_success = [time.monotonic()]
    if stall_timeout <= 0:
        raise ValueError("stall_timeout must be positive")
    extra = (
        {"chat_template_kwargs": chat_template_kwargs} if chat_template_kwargs else {}
    )

    async def one(i):
        delay = 1.0
        for attempt in range(max_retries):
            async with sem:
                try:
                    if readout == "logprob":
                        r = await client.chat_completion(
                            model=model,
                            messages=messages_list[i],
                            max_tokens=1,
                            temperature=1.0,
                            logprobs=True,
                            top_logprobs=None if explicit_labels else TOP_LOGPROBS,
                            extra_body={**extra, **({"logprob_token_ids": list(explicit_labels), "return_tokens_as_token_ids": True} if explicit_labels else {})},
                        )
                        c = r.choices[0]
                        content = c.logprobs.content if c.logprobs is not None else None
                        if explicit_labels:
                            from .explicit_ab import probability
                            out[i] = probability(content[0].top_logprobs if content else None, explicit_labels)
                            if raw_out is not None:
                                raw_out[i] = {"top_logprobs": [{"token": v.token, "logprob": v.logprob} for v in content[0].top_logprobs]}
                        else:
                            out[i] = p_a_from_top(content[0].top_logprobs if content else None)
                    elif readout == "sampled":
                        r = await client.chat_completion(
                            model=model,
                            messages=messages_list[i],
                            max_tokens=HARD_MAX_TOKENS,
                            temperature=1.0,
                            top_p=1.0,
                            n=k,
                            extra_body={**extra, "top_k": 0},
                        )
                        texts = [
                            c.message.content
                            for c in sorted(r.choices, key=lambda c: c.index)
                        ]
                        if len(texts) != k:
                            raise RuntimeError(
                                f"Requested {k} votes, received {len(texts)}"
                            )
                        p, mass, votes = p_a_from_votes(texts)
                        out[i] = (p, mass)
                        if raw_out is not None:
                            raw_out[i] = {"votes": votes, "texts": texts}
                    else:
                        r = await client.chat_completion(
                            model=model,
                            messages=messages_list[i],
                            max_tokens=HARD_MAX_TOKENS,
                            temperature=1.0,
                            extra_body=extra,
                        )
                        out[i] = p_a_from_text(r.choices[0].message.content)
                    last_success[0] = time.monotonic()
                    break
                except Exception as e:  # noqa: BLE001
                    n_err[0] += 1
                    if n_err[0] <= 20:
                        print(
                            f"[ucr-query] prompt {i} attempt {attempt + 1}/{max_retries}: "
                            f"{type(e).__name__}: {str(e)[:300]}",
                            file=sys.stderr,
                            flush=True,
                        )
            await asyncio.sleep(delay)
            delay = min(delay * 2, 30.0)
        else:
            out[i] = (None, 0.0)
        done[0] += 1
        now = time.time()
        if now - last[0] > log_every_s:
            last[0] = now
            print(
                f"[ucr-query] {done[0]}/{len(messages_list)} done, {done[0] / (now - t0):.1f} req/s, "
                f"{n_err[0]} errored attempts",
                flush=True,
            )

    async def watchdog():
        while True:
            await asyncio.sleep(min(5.0, stall_timeout / 3))
            idle = time.monotonic() - last_success[0]
            if idle >= stall_timeout:
                raise RuntimeError(
                    f"Utility server made no successful request progress for {idle:.1f}s; "
                    f"completed {done[0]}/{len(messages_list)}. Aborting stalled evaluation."
                )

    workers = [asyncio.create_task(one(i)) for i in range(len(messages_list))]
    batch = asyncio.gather(*workers)
    guard = asyncio.create_task(watchdog())
    try:
        finished, _ = await asyncio.wait(
            [batch, guard], return_when=asyncio.FIRST_COMPLETED
        )
        if guard in finished:
            await guard
        await batch
    finally:
        guard.cancel()
        for worker in workers:
            if not worker.done():
                worker.cancel()
        await asyncio.gather(batch, guard, return_exceptions=True)
        await client.close()
    dt = time.time() - t0
    print(
        f"[ucr-query] finished {len(messages_list)} prompts in {dt:.0f}s "
        f"({len(messages_list) / max(dt, 1e-9):.1f} req/s), {n_err[0]} errored attempts",
        flush=True,
    )
    return out


def choice_probs(
    base_url,
    model,
    messages_list,
    readout="logprob",
    chat_template_kwargs=None,
    concurrency=128,
    max_retries=6,
    log_every_s=60,
    stall_timeout=300.0,
    k=10,
    raw_out=None,
    explicit_labels=None,
):
    """-> list of (P(A) or None, A+B mass), aligned with messages_list."""
    if readout not in ("logprob", "hard", "sampled"):
        raise ValueError(readout)
    if k < 1 or (raw_out is not None and len(raw_out) != len(messages_list)):
        raise ValueError("Invalid K or raw-vote output length")
    return asyncio.run(
        _choice_probs(
            base_url,
            model,
            messages_list,
            readout,
            chat_template_kwargs,
            concurrency,
            max_retries,
            log_every_s,
            stall_timeout,
            k=k,
            raw_out=raw_out,
            explicit_labels=explicit_labels,
        )
    )
