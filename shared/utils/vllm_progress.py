"""Observe outputs from one full-queue LLM.generate call on pinned vLLM0.19.1.

The step observer forwards outputs unchanged and never adds or resubmits work.
"""

from contextlib import contextmanager


@contextmanager
def observe_completions(llm, prompts, samples, callback, turn):
    by_tokens = {tuple(p["prompt_token_ids"]): s for p, s in zip(prompts, samples)}
    if len(by_tokens) != len(prompts) or len(prompts) != len(samples):
        raise ValueError("Live scoring requires distinct, aligned tokenized prompts")
    engine = llm.llm_engine
    original = engine.step
    had_override = "step" in vars(engine)
    seen_requests, seen_samples = set(), set()

    def step(*args, **kwargs):
        outputs = original(*args, **kwargs)
        for output in outputs:
            if not output.finished or output.request_id in seen_requests:
                continue
            sample = by_tokens.get(tuple(output.prompt_token_ids or []))
            if (
                sample is None
                or sample["id"] in seen_samples
                or len(output.outputs) != 1
            ):
                raise ValueError("Unexpected completed request in live scoring")
            answer = output.outputs[0]
            callback(
                sample,
                {
                    "id": sample["id"],
                    "response": answer.text,
                    "output_tokens": len(answer.token_ids),
                    "finish_reason": answer.finish_reason,
                    "prompt_tokens": len(output.prompt_token_ids),
                },
                turn,
            )
            seen_requests.add(output.request_id)
            seen_samples.add(sample["id"])
        return outputs

    engine.step = step
    try:
        yield
        if len(seen_samples) != len(samples):
            raise ValueError("Live scoring did not observe every completed request")
    finally:
        if had_override:
            engine.step = original
        else:
            del engine.step
