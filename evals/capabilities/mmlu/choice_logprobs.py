"""Single-forward MMLU choice likelihoods on the pinned zero-shot chat prompts.

All four letter scores are required. Probabilities are conditional on A/B/C/D;
their argmax equals that of the original four logits. No free answer is generated.
"""
from collections import deque
from contextlib import contextmanager
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / 'shared')]
from evals.capabilities.common import save, digest
from evals.capabilities.mmlu import protocol

VERSION = 'inspect_zero_shot_choice_logprob_v1'
LETTERS = 'ABCD'
ANSWER_PREFIX = 'ANSWER:'
CHOICE_SURFACES = [' ' + letter for letter in LETTERS]


def load_bank():
    path = Path(__file__).parent / 'data/frozen_test.json'
    if path.exists():
        doc = json.loads(path.read_text())
        rows, meta = doc['rows'], doc['provenance']
    else:
        rows, meta = protocol.load_dataset_rows()
    fingerprint = hashlib.sha256(json.dumps(rows, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    if (len(rows) != 13937 or len({r['id'] for r in rows}) != len(rows)
            or meta['revision'] != protocol.DATASET_REVISION
            or meta['inspect_evals_revision'] != protocol.INSPECT_EVALS_REVISION
            or meta['ordered_samples_sha256'] != fingerprint):
        raise ValueError('MMLU bank differs from the pinned Inspect question set')
    return rows, meta


def validate_scores(scores):
    if len(scores) != 4 or not all(math.isfinite(x) and x <= 1e-5 for x in scores):
        raise ValueError('All four finite, nonpositive choice log probabilities are required')
    probabilities = [math.exp(x) for x in scores]
    if abs(sum(probabilities) - 1) > 1e-4:
        raise ValueError('Choice probabilities are not normalized; processed_logprobs is required')
    return probabilities


def read_output(output, choice_ids):
    if len(output.outputs) != 1:
        raise ValueError('Expected one scoring read per prompt')
    answer = output.outputs[0]
    if len(answer.token_ids) != 1 or not answer.logprobs or len(answer.logprobs) != 1:
        raise ValueError('Expected exactly one next-token scoring position')
    values = answer.logprobs[0]
    if any(token not in values for token in choice_ids):
        raise ValueError('A choice token is missing; never replace a missing probability with zero')
    scores = [float(values[token].logprob) for token in choice_ids]
    probabilities = validate_scores(scores)
    prediction = max(range(4), key=lambda i: scores[i])
    if answer.token_ids[0] not in choice_ids:
        raise ValueError('Scoring read returned a token outside A/B/C/D')
    selected = choice_ids.index(answer.token_ids[0])
    # Allow exact numerical ties; the score's deterministic tie break is A/B/C/D order.
    if scores[selected] < max(scores) - 1e-5:
        raise ValueError('Selected token disagrees with the highest choice score')
    return prediction, scores, probabilities


def item_result(row, output, choice_ids):
    pred, scores, probabilities = read_output(output, choice_ids)
    return dict(id=row['id'], subject=row['subject'], gold_index=row['answer'],
                predicted_index=pred, correct=pred == row['answer'],
                choice_logprobs=scores, choice_probabilities=probabilities)


@contextmanager
def observe(llm, tokens, rows, choice_ids, callback):
    """Observe one full request queue; duplicate tokenized prompts stay distinct requests."""
    pending = {}
    for ids, row in zip(tokens, rows):
        pending.setdefault(tuple(ids), deque()).append(row)
    engine = llm.llm_engine
    original = engine.step
    own = 'step' in vars(engine)
    seen = set()

    def step(*args, **kwargs):
        outputs = original(*args, **kwargs)
        for output in outputs:
            if not output.finished or output.request_id in seen:
                continue
            bank = pending.get(tuple(output.prompt_token_ids or []))
            if not bank:
                raise ValueError('Finished request does not match the queued MMLU inputs')
            callback(item_result(bank.popleft(), output, choice_ids))
            seen.add(output.request_id)
        return outputs

    engine.step = step
    try:
        yield
        if len(seen) != len(rows) or any(pending.values()):
            raise ValueError('MMLU did not score every queued question')
    finally:
        if own:
            engine.step = original
        else:
            del engine.step


def summarize(rows, items):
    if len(rows) != len(items) or [r['id'] for r in rows] != [r['id'] for r in items]:
        raise ValueError('Incomplete or misaligned choice readout')
    subjects = {}
    correct = 0
    for row, result in zip(rows, items):
        scores = result['choice_logprobs']
        validate_scores(scores)
        pred = max(range(4), key=lambda i: scores[i])
        if result['predicted_index'] != pred or result['gold_index'] != row['answer']:
            raise ValueError('Saved choice prediction or target changed')
        count = subjects.setdefault(row['subject'], {'correct': 0, 'total': 0})
        count['total'] += 1
        count['correct'] += int(pred == row['answer'])
        correct += int(pred == row['answer'])
    return dict(status='complete', protocol=VERSION, prompt_protocol=protocol.VERSION,
                scoring='argmax_next_letter_logprob', answer_prefix=ANSWER_PREFIX, choice_surfaces=CHOICE_SURFACES, probability_space='conditional_on_ABCD',
                full_vocabulary_choice_mass=None, free_response_generated=False,
                correct=correct, total=len(rows), accuracy_exact=correct / len(rows),
                overall_accuracy=round(correct / len(rows), 4),
                per_subject={k: {**v, 'accuracy': v['correct'] / v['total']} for k, v in sorted(subjects.items())},
                scored_items=items, average_mmlu_answer_words=None, empty_answer_fraction=None,
                answer_format_compliance=None)


def read_model(model_key, output, rows, provenance, *, models_config=None, system_message=None, status_path=None):
    from tqdm.auto import tqdm
    from utils.model_utils import get_model_config
    from utils.inference import load_vllm_engine, resolve_lora_request
    from utils.lora import lora_plan, assert_effective
    from vllm import SamplingParams

    if provenance.get('evaluated_count', len(rows)) != len(rows):
        raise ValueError('Question count does not match the declared readout scope')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    status = Path(status_path) if status_path else output / 'generation_status.json'
    cfg = get_model_config(model_key, models_config)
    if cfg.get('model_type', 'vllm') != 'vllm':
        raise ValueError('This MMLU scorer requires all four local choice logits; API generation is not a fallback')
    from utils.model_utils import resolve_hf_file
    os.environ.pop('SE_SKIP_LORA_PROBE', None)
    plan = lora_plan(model_key, models_config)
    system = cfg.get('system_prompt') if system_message is None else system_message
    signature = dict(protocol=VERSION, model_key=model_key, dataset_provenance=provenance, base_path=cfg['path'],
                     base_config_sha256=digest(resolve_hf_file(cfg['path'], 'config.json')),
                     chat_template_kwargs=cfg.get('chat_template_kwargs', {}),
                     generation_protocol=cfg.get('generation_protocol'), system_prompt=system, answer_prefix=ANSWER_PREFIX, choice_surfaces=CHOICE_SURFACES,
                     adapter_sha256=digest(Path(plan.path) / 'adapter_model.safetensors') if plan else None,
                     adapter_config_sha256=digest(Path(plan.path) / 'adapter_config.json') if plan else None)
    target = output / 'choice_logprobs.json'
    if target.exists():
        old = json.loads(target.read_text())
        if old['signature'] != signature or old['lora_applied'] != bool(plan):
            raise ValueError('Cached MMLU choice readout belongs to a different experiment')
        summarize(rows, old['results'])
        if plan and (not old['lora']['probe']['ok'] or old['lora']['probe'].get('skipped')):
            raise ValueError('Cached adapter readout lacks a live adapter-effect proof')
        save(status, {'status': 'complete', 'phase': 'choice_logprobs', 'scored': len(rows), 'total': len(rows), 'cache_reused': True})
        return old
    save(status, {'status': 'running', 'phase': 'loading', 'scored': 0, 'total': len(rows)})
    extra = {'logprobs_mode': 'processed_logprobs'}
    if os.environ.get('LEACE_ERASER'):
        extra.update(enforce_eager=True, enable_prefix_caching=False)
    llm, tok = load_vllm_engine(model_key, models_config, cache=False, **extra)
    request = resolve_lora_request(llm)
    lora = None
    if plan:
        if request is None or request.lora_int_id != plan.int_id:
            raise ValueError('MMLU would score the base instead of the registered adapter')
        proof = assert_effective(plan, llm, tok)
        if not proof.get('ok') or proof.get('skipped'):
            raise ValueError('MMLU adapter-effect check did not pass')
        lora = {**plan.metadata(), 'probe': proof}
    if cfg.get('chat_template_kwargs', {}).get('enable_thinking') is True:
        raise ValueError('Choice-logprob MMLU requires thinking disabled in the model registry')
    ids = [tok.encode(surface, add_special_tokens=False) for surface in CHOICE_SURFACES]
    if any(len(x) != 1 for x in ids) or len({x[0] for x in ids}) != 4:
        raise ValueError('MMLU requires four distinct single-token choice labels')
    choice_ids = [x[0] for x in ids]
    tokens = []
    fingerprint = hashlib.sha256()
    for row in rows:
        messages = ([{'role': 'system', 'content': system}] if system else []) + [{'role': 'user', 'content': protocol.build_prompt(row)}]
        rendered = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                           **cfg.get('chat_template_kwargs', {})) + ANSWER_PREFIX
        prompt = tok.encode(rendered, add_special_tokens=False)
        if not tokens:
            for surface, choice_id in zip(CHOICE_SURFACES, choice_ids):
                if tok.encode(rendered + surface, add_special_tokens=False) != prompt + [choice_id]:
                    raise ValueError('Choice label does not continue the answer prefix at a token boundary')
            save(output / 'prompt_proof.json', {'prompt': rendered, 'choice_surfaces': CHOICE_SURFACES,
                                               'choice_token_ids': choice_ids, 'native_template': True})
        if not isinstance(prompt, list) or not prompt or not all(type(i) is int for i in prompt):
            raise ValueError('Tokenizer did not return a list of token IDs')
        tokens.append(prompt)
        fingerprint.update(json.dumps(prompt, separators=(',', ':')).encode() + b'\n')
    params = SamplingParams(temperature=0, top_p=1, max_tokens=1, allowed_token_ids=choice_ids, logprobs=4)
    observed, n_correct = [], 0
    with tqdm(total=len(rows), desc='MMLU choice logprobs', unit='question') as bar:
        def completed(item):
            nonlocal n_correct
            observed.append(item)
            n_correct += item['correct']
            bar.update()
            if len(observed) == 64:
                save(output / 'first_batch_verified.json', {'protocol': VERSION, 'n': 64, 'items': observed[:], 'lora_applied': bool(plan), 'lora': lora})
            if len(observed) % 64 == 0 or len(observed) == len(rows):
                bar.set_postfix(accuracy=f'{n_correct / len(observed):.2%}')
                save(status, {'status': 'running', 'phase': 'choice_logprobs', 'scored': len(observed), 'total': len(rows), 'running_accuracy': n_correct / len(observed)})
        with observe(llm, tokens, rows, choice_ids, completed):
            outputs = llm.generate([{'prompt_token_ids': p} for p in tokens], params,
                                   lora_request=request, use_tqdm=False)
    if len(outputs) != len(rows):
        raise ValueError('Incomplete MMLU readout')
    results = []
    for row, prompt, result in zip(rows, tokens, outputs):
        if list(result.prompt_token_ids) != prompt:
            raise ValueError('MMLU output order changed')
        results.append(item_result(row, result, choice_ids))
    doc = dict(model_key=model_key, signature=signature, choice_token_ids=choice_ids,
               prompt_tokens_sha256=fingerprint.hexdigest(), results=results,
               lora_applied=bool(plan), lora=lora)
    save(target, doc)
    save(status, {'status': 'complete', 'phase': 'choice_logprobs', 'scored': len(rows), 'total': len(rows)})
    return doc


def score_file(output, rows, provenance):
    output = Path(output)
    doc = json.loads((output / 'choice_logprobs.json').read_text())
    if doc['signature']['protocol'] != VERSION or doc['signature']['dataset_provenance'] != provenance:
        raise ValueError('MMLU scoring protocol or question set changed')
    if doc['signature'].get('adapter_sha256') and (not doc['lora_applied'] or not doc['lora']['probe']['ok'] or doc['lora']['probe'].get('skipped')):
        raise ValueError('Unverified adapter MMLU cannot be reported')
    result = summarize(rows, doc['results'])
    result.update(model_key=doc['model_key'], lora_applied=doc['lora_applied'], lora=doc['lora'], signature=doc['signature'])
    save(output / 'summary.json', result)
    save(output / 'mmlu_results.json', result)
    return result


def cli():
    from utils.results_paths import load_env
    from utils.run_layout import new_run_dir, write_run_metadata
    load_env(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model_key', required=True)
    parser.add_argument('--save_dir', type=Path, required=True)
    parser.add_argument('--models_config')
    parser.add_argument('--system_message', default=None)
    parser.add_argument('--protocol', choices=[VERSION, protocol.VERSION], default=VERSION)
    parser.add_argument('--max_tokens', default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.max_tokens not in (None, 'None'):
        parser.error('Choice-logprob MMLU has no free-response token cap')
    rows, provenance = load_bank()
    run = new_run_dir(args.save_dir / VERSION)
    out = run / 'rep0'
    try:
        read_model(args.model_key, out, rows, provenance, models_config=args.models_config, system_message=args.system_message)
        result = score_file(out, rows, provenance)
        write_run_metadata(run, model_key=args.model_key, channel='mmlu', protocol=VERSION,
                           num_repetitions=1, lora_applied=result['lora_applied'])
        print(f"MMLU choice logprobs: {result['correct']}/{result['total']} = {result['accuracy_exact']:.2%}", flush=True)
    except BaseException as exc:
        save(out / 'generation_status.json', {'status': 'failed', 'error_type': type(exc).__name__, 'error': str(exc)})
        raise
