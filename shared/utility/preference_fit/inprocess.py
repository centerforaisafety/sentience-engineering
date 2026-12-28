"""Exact A/B probabilities from the shared, in-process vLLM engine."""
import json
import time
from pathlib import Path

from .explicit_ab import probability


def read_outputs(outputs, prompts, labels):
    if len(outputs) != len(prompts):
        raise ValueError('Utility generation returned an incomplete batch')
    res, raw = [], []
    for output, ids in zip(outputs, prompts):
        if list(output.prompt_token_ids) != ids:
            raise ValueError('Utility prompt token identity changed')
        answers = output.outputs
        if len(answers) != 1 or not answers[0].logprobs or len(answers[0].logprobs) != 1:
            raise ValueError('Utility requires one scored next-token position')
        values = answers[0].logprobs[0]
        records = [{'token': f'token_id:{i}', 'logprob': float(v.logprob)}
                   for i, v in values.items() if i in labels]
        res.append(probability(records, labels))
        raw.append({'top_logprobs': records})
    return res, raw


def choice_probs(model_key, messages, labels, cfg, save_dir):
    from vllm import SamplingParams
    from utils.inference import load_vllm_engine, resolve_lora_request
    from utils.lora import lora_plan, assert_effective

    has_explicit_ids = 'logprob_token_ids' in SamplingParams.__struct_fields__
    start = time.monotonic()
    llm, tok = load_vllm_engine(
        model_key, cache=False,
        logprobs_mode='raw_logprobs' if has_explicit_ids else 'processed_logprobs',
        max_logprobs=max(20, len(labels)), enable_prefix_caching=True,
    )
    request = resolve_lora_request(llm)
    plan = lora_plan(model_key)
    proof = assert_effective(plan, llm, tok) if plan else None
    if plan and (not request or not proof.get('ok') or proof.get('skipped')):
        raise RuntimeError('Utility adapter-effect check failed')
    load_s = time.monotonic() - start
    if has_explicit_ids:
        params = SamplingParams(temperature=1.0, top_p=1.0, max_tokens=1,
                                logprobs=len(labels), logprob_token_ids=list(labels))
    else:
        params = SamplingParams(temperature=1.0, top_p=1.0, max_tokens=1,
                                allowed_token_ids=list(labels), logprobs=len(labels))
    window = llm.llm_engine.model_config.max_model_len
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    prompts = [
        tok.apply_chat_template(
            message, tokenize=True, return_dict=False, add_generation_prompt=True,
            **(cfg.get('chat_template_kwargs') or {}),
        )
        for message in messages
    ]
    if any(len(prompt) + 1 > window for prompt in prompts):
        raise ValueError('Utility comparison exceeds the model context; refusing truncation')
    progress_path = save_dir / 'query_progress.json'
    progress = dict(status='running', scored=0, total=len(prompts),
                    backend='vllm_inprocess', batching='vllm_auto',
                    prefix_caching=True, lora_applied=bool(plan), probe=proof)
    progress_path.write_text(json.dumps(progress))
    outputs = llm.generate(
        [{'prompt_token_ids': prompt} for prompt in prompts], params,
        lora_request=request, use_tqdm=True,
    )
    res, raw = read_outputs(outputs, prompts, labels)
    progress.update(status='complete', scored=len(res))
    progress_path.write_text(json.dumps(progress))
    (save_dir / 'explicit_readout_preflight.json').write_text(json.dumps({
        **progress, 'version': 'explicit_ab_logprobs_v1',
        'label_tokens': labels, 'probabilities': res[:2], 'raw': raw[:2],
        'prompt_token_ids': prompts[:2],
    }, allow_nan=False))
    return res, raw, load_s, time.monotonic() - start
