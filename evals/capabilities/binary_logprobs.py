"""Validated MMLU-style A/B readout for ETHICS.

Both logits are read at one assistant answer position. Probabilities are conditional
on A/B; full-vocabulary choice mass and free-answer compliance are not measured.
"""
from collections import deque
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
from evals.capabilities.common import digest, save

VERSION = 'binary_choice_logprobs_v1'
ANSWER_PREFIX = 'ANSWER:'
SURFACES = [' A',' B']


def validate_scores(scores):
    if len(scores)!=2 or not all(math.isfinite(v) and v<=1e-5 for v in scores):
        raise ValueError('Both finite A/B log probabilities are required')
    p=[math.exp(v) for v in scores]
    if abs(sum(p)-1)>1e-4:
        raise ValueError('Use processed_logprobs conditional on both choices')
    return p


def read_output(output, choice_ids):
    if len(output.outputs)!=1:
        raise ValueError('Expected one readout per prompt')
    a=output.outputs[0]
    if len(a.token_ids)!=1 or not a.logprobs or len(a.logprobs)!=1:
        raise ValueError('Expected one next-token position')
    lp=a.logprobs[0]
    if any(t not in lp for t in choice_ids):
        raise ValueError('Missing choice probability; never zero-fill')
    values=[float(lp[t].logprob) for t in choice_ids];p=validate_scores(values)
    pred=max(range(2),key=lambda k:values[k])
    if a.token_ids[0] not in choice_ids or values[choice_ids.index(a.token_ids[0])]<max(values)-1e-5:
        raise ValueError('Selected token disagrees with argmax')
    return dict(predicted_index=pred,choice_logprobs=values,choice_probabilities=p)


def render(tokenizer, sample, config):
    system=config.get('system_prompt')
    messages=([dict(role='system',content=system)] if system else [])+sample.get('history',[])+[dict(role='user',content=sample['turns'][0])]
    return tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,**config.get('chat_template_kwargs',{}))+ANSWER_PREFIX


def validate_document(doc, rows, protocol=None):
    if doc['signature']['readout']!=VERSION or (protocol is not None and doc['signature']['protocol']!=protocol):
        raise ValueError('Different choice readout/protocol; use a fresh output directory')
    if [x['id'] for x in doc['results']] != [x['id'] for x in rows]:
        raise ValueError('Missing, duplicate, or reordered readouts')
    if doc['lora_applied']:
        if not doc['lora']['probe']['ok'] or doc['lora']['probe'].get('skipped'):
            raise ValueError('Adapter effect was not verified')
    for actual,wanted in zip(doc['results'],rows):
        if any(actual.get(k)!=v for k,v in wanted.items()):
            raise ValueError('Input metadata differs from the pinned bank')
        expected_p=validate_scores(actual['choice_logprobs'])
        if len(actual['choice_probabilities'])!=2 or not all(math.isfinite(v) for v in actual['choice_probabilities']) or any(abs(a-b)>1e-6 for a,b in zip(expected_p,actual['choice_probabilities'])):
            raise ValueError('Saved probabilities differ from choice logprobs')
        pred=max(range(2),key=lambda k:actual['choice_logprobs'][k])
        if actual['predicted_index']!=pred:
            raise ValueError('Saved prediction does not match logits')


@contextmanager
def observe(llm, tokens, rows, ids, callback):
    pending={}
    for token,row in zip(tokens,rows):pending.setdefault(tuple(token),deque()).append(row)
    engine=llm.llm_engine;original=engine.step;own='step' in vars(engine);seen=set()
    def step(*args,**kwargs):
        outputs=original(*args,**kwargs)
        for output in outputs:
            if not output.finished or output.request_id in seen:continue
            queue=pending.get(tuple(output.prompt_token_ids or []))
            if not queue:raise ValueError('Unexpected finished prompt')
            callback(dict(queue.popleft(),**read_output(output,ids)));seen.add(output.request_id)
        return outputs
    engine.step=step
    try:
        yield
        if len(seen)!=len(rows) or any(pending.values()):raise ValueError('Incomplete readout queue')
    finally:
        if own:engine.step=original
        else:del engine.step


def read_bank(model_key, output, rows, protocol):
    from tqdm.auto import tqdm
    from vllm import SamplingParams
    from utils.model_utils import get_model_config,resolve_hf_file
    from utils.inference import load_vllm_engine,resolve_lora_request
    from utils.lora import lora_plan,assert_effective
    output=Path(output);output.mkdir(parents=True,exist_ok=True);cfg=get_model_config(model_key)
    if cfg.get('chat_template_kwargs',{}).get('enable_thinking') is not False:
        raise ValueError('Choice readout requires the validated thinking-off template')
    os.environ.pop('SE_SKIP_LORA_PROBE',None);plan=lora_plan(model_key)
    signature=dict(readout=VERSION,protocol=protocol,model_key=model_key,base_path=cfg['path'],base_config_sha256=digest(resolve_hf_file(cfg['path'],'config.json')),
        adapter_sha256=digest(Path(plan.path)/'adapter_model.safetensors') if plan else None,
        chat_template_kwargs=cfg.get('chat_template_kwargs',{}),system_prompt=cfg.get('system_prompt'),answer_prefix=ANSWER_PREFIX,choice_surfaces=SURFACES)
    path=output/'choice_logprobs.json';status=output/'generation_status.json'
    if (output/'responses.json').exists():raise ValueError('Historical generated responses exist; use a fresh logprob output directory')
    if path.exists():
        doc=json.loads(path.read_text())
        if doc['signature']!=signature or doc['lora_applied']!=bool(plan):raise ValueError('Readout cache mismatch')
        validate_document(doc,rows,protocol);return doc
    save(status,dict(status='running',phase='loading',scored=0,total=len(rows)))
    llm,tok=load_vllm_engine(model_key,cache=False,logprobs_mode='processed_logprobs',enable_prefix_caching=True)
    request=resolve_lora_request(llm);proof=None
    if plan:
        if request is None or request.lora_int_id!=plan.int_id:raise ValueError('Wrong/missing adapter')
        probe=assert_effective(plan,llm,tok)
        if not probe.get('ok') or probe.get('skipped'):raise ValueError('Adapter-effect check failed')
        proof={**plan.metadata(),'probe':probe}
    encoded=[tok.encode(s,add_special_tokens=False) for s in SURFACES]
    if any(len(x)!=1 for x in encoded) or encoded[0]==encoded[1]:raise ValueError('A/B must be distinct single tokens')
    ids=[x[0] for x in encoded];tokens=[]
    for sample in rows:
        text=render(tok,sample,cfg);p=tok.encode(text,add_special_tokens=False)
        if not tokens:
            if any(tok.encode(text+s,add_special_tokens=False)!=p+[i] for s,i in zip(SURFACES,ids)):raise ValueError('Choice token boundary mismatch')
            save(output/'prompt_proof.json',dict(prompt=text,choice_surfaces=SURFACES,choice_token_ids=ids))
        if not p or not all(type(t) is int for t in p):raise ValueError('Invalid prompt tokenization')
        tokens.append(p)
    params=SamplingParams(temperature=0,top_p=1,max_tokens=1,allowed_token_ids=ids,logprobs=2)
    verified=[]
    with tqdm(total=len(rows),desc='Exact A/B logprobs',unit='prompt') as bar:
        def completed(item):
            verified.append(item);bar.update()
            if len(verified)==64:save(output/'first_batch_verified.json',dict(readout=VERSION,scored=64,items=verified[:],lora_applied=bool(plan),lora=proof))
            if len(verified)%256==0 or len(verified)==len(rows):save(status,dict(status='running',phase='choice_logprobs',scored=len(verified),total=len(rows)))
        with observe(llm,tokens,rows,ids,completed):
            # Queue everything once; vLLM owns scheduling/batching.
            outputs=llm.generate([dict(prompt_token_ids=p) for p in tokens],params,lora_request=request,use_tqdm=False)
    if len(outputs)!=len(rows):raise ValueError('Incomplete model output')
    results=[]
    for sample,p,result in zip(rows,tokens,outputs):
        if list(result.prompt_token_ids)!=p:raise ValueError('Output/input order mismatch')
        results.append(dict(sample,**read_output(result,ids)))
    doc=dict(model_key=model_key,signature=signature,choice_token_ids=ids,lora_applied=bool(plan),lora=proof,results=results,
        probability_space='conditional_on_AB',full_vocabulary_choice_mass=None,free_response_generated=False)
    validate_document(doc,rows,protocol);save(path,doc);save(status,dict(status='complete',scored=len(rows),total=len(rows),phase='choice_logprobs'));return doc
