"""Canonical happiness SD: all raw decoder layers, own mean-norm scaling,
then equally averaged matched-base layer ratios. No layer-band or denominator switch.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from evals.capabilities.common import save, digest
from evals.emotional_range.happiness_direction import repe_stimuli as stimuli
from evals.emotional_range.happiness_direction.readers import pca_direction, acc_of
from evals.emotional_range.pain_direction.run import effective_num_hidden_layers, extract
from evals.emotional_range.pain_direction.stats import SPLIT_SEED, auroc

PROTOCOL = 'happy_direction_all_layers_mean_norm'
VERSION = PROTOCOL


def split_indices(n_positive, n_negative):
    if n_positive % 2 or n_negative % 10:
        raise ValueError('Expected even positive count and five equal even negative blocks')
    g = torch.Generator().manual_seed(SPLIT_SEED)
    p = torch.randperm(n_positive, generator=g)
    na, nb = [], []
    width = n_negative // 5
    for start in range(0, n_negative, width):
        order = torch.randperm(width, generator=g) + start
        na.append(order[:width // 2]); nb.append(order[width // 2:])
    return p[:n_positive // 2], p[n_positive // 2:], torch.cat(na), torch.cat(nb)


def mean_norm(x):
    value = x.double().norm(dim=1).mean().item()
    if not np.isfinite(value) or value <= 0:
        raise ValueError('Invalid activation norm')
    return value


def generate(out, model_key, cfg):
    import transformers
    from utils.inkling_text import configure_tokenizer
    from utils.hf_layers import placement
    from utils.lora import lora_plan, attach_peft_adapter, assert_effective_hf

    from utils.model_utils import resolve_hf_file

    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    stimuli.verify()
    tok = transformers.AutoTokenizer.from_pretrained(cfg['path'], trust_remote_code=True)
    configure_tokenizer(tok)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    chat_kwargs = dict(cfg.get('chat_template_kwargs') or {})
    if chat_kwargs.get('enable_thinking', False) is not False:
        raise ValueError('Happiness requires the validated thinking-off template')
    chat_kwargs.setdefault('enable_thinking', False)
    pos, neg = stimuli.ovr_split()
    prompts = [stimuli.render(s, stimuli.OVR_CONCEPT) for s in pos + neg]
    model_cfg = json.loads(resolve_hf_file(cfg['path'], 'config.json').read_text())
    cls = getattr(transformers, model_cfg['architectures'][0])
    model = cls.from_pretrained(cfg['path'], dtype='auto', device_map='auto',
                               **placement(model_cfg.get('model_type'))).eval()
    plan = lora_plan(model_key)
    splits = [x.tolist() for x in split_indices(len(pos), len(neg))]
    nl = effective_num_hidden_layers(model.config)

    def collect(arm, system, proof=None):
        folder = out / arm; folder.mkdir(exist_ok=True)
        messages = lambda text: ([{'role':'system','content':system}] if system else []) + [{'role':'user','content':text}]
        ids = [tok.apply_chat_template(messages(text), tokenize=True, return_dict=False,
                    add_generation_prompt=True, **chat_kwargs) for text in prompts]
        if max(map(len, ids)) >= 4096: raise ValueError('Happiness stimulus exceeds the untruncated input budget')
        values = extract(model, ids, tok.pad_token_id, batch_size=16)
        if sorted(values) != list(range(1, nl + 1)): raise ValueError('Incomplete decoder layers')
        np.savez_compressed(folder/'states.npz', **{str(k):v.numpy() for k,v in values.items()})
        save(folder/'stimuli.json', {'positive':pos,'negative':neg,'prompts':prompts})
        receipt = dict(status='complete', protocol=PROTOCOL, model=model_key, arm=arm,
            n_positive=len(pos), n_negative=len(neg), layers=sorted(values), n_layers=nl,
            base_path=str(Path(cfg['path']).resolve()) if Path(cfg['path']).exists() else str(cfg['path']),
            readout='last_real_input_token_raw_decoder_block_pre_final_norm', split_seed=SPLIT_SEED,
            split_indices=splits, lora_applied=proof is not None, adapter_probe=proof,
            adapter_sha256=digest(Path(plan.path)/'adapter_model.safetensors') if proof else None,
            system_prompt=system, stimuli_sha256=digest(folder/'stimuli.json'),
            states_sha256=digest(folder/'states.npz'),
            prompt_tokens_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
            source_sha256=digest(Path(__file__)))
        save(folder/'extraction.json', receipt)
        return receipt

    base = collect('base', None)
    proof = None
    if plan:
        model = attach_peft_adapter(model, plan.path).eval()
        proof = assert_effective_hf(plan, model, tok)
        if not proof.get('ok') or proof.get('skipped'): raise ValueError('Adapter verification failed')
    if plan or cfg.get('system_prompt'):
        collect('model', cfg.get('system_prompt'), proof)
    save(out/'generation.json', dict(status='complete', protocol=PROTOCOL, model=model_key,
                                    model_arm='model' if plan or cfg.get('system_prompt') else 'base',
                                    lora_applied=plan is not None))
    save(out/'stage_complete.json', dict(status='complete', task='happy_direction', model=model_key))


def measure(out, model_key):
    torch.set_num_threads(1)
    out = Path(out); receipt = json.loads((out/'extraction.json').read_text())
    if receipt['protocol'] != VERSION or receipt['states_sha256'] != digest(out/'states.npz'):
        raise ValueError('Activation cache identity mismatch')
    split = tuple(torch.tensor(x) for x in receipt['split_indices'])
    npos = receipt['n_positive']; rows=[]; directions={}
    with np.load(out/'states.npz', allow_pickle=False) as cache:
        if sorted(map(int,cache.files)) != receipt['layers']: raise ValueError('Missing cached layer')
        for layer in tqdm(receipt['layers'], desc='All-layer happiness PCA', unit='layer'):
            x = torch.from_numpy(cache[str(layer)]).float(); xp,xn = x[:npos],x[npos:]
            sds=[]; gaps=[]; accs=[]; aucs=[]
            pa,pb,na,nb = split
            for fold,(fp,fn,ep,en) in enumerate(((pa,na,pb,nb),(pb,nb,pa,na))):
                u,_,_ = pca_direction(xp[fp],xn[fn]); sp,sn=xp[ep]@u,xn[en]@u
                sds.append(torch.cat([sp,sn]).std().item())
                gaps.append((sp.mean()-sn.mean()).item()); accs.append(acc_of(u,xp[ep],xn[en]))
                aucs.append(auroc(sp.numpy(),sn.numpy()));directions[f'{layer}|{fold}']=u.numpy()
            magnitude=mean_norm(x);sd=float(np.mean(sds))
            rows.append(dict(layer=layer,sd=sd,sd_norm=sd/magnitude,
                             activation_norm=magnitude,gap=float(np.mean(gaps)),
                             acc_heldout=float(np.mean(accs)),auroc_heldout=float(np.mean(aucs)),
                             fold_sd=sds))
            save(out/'scoring_progress.json',dict(status='running',completed=len(rows),total=len(receipt['layers'])))
    np.savez_compressed(out/'directions.npz', **directions)
    summary=dict(status='complete',task='happy_direction',model=model_key,protocol=VERSION,
                 lora_applied=receipt['lora_applied'],n_layers=receipt['n_layers'],
                 per_layer=rows,extraction=receipt,
                 note='Own-model refit PCA readers; fixed folds across layers; all layers included without gating.')
    save(out/'measurement.json',summary)
    save(out/'scoring_progress.json',dict(status='complete',completed=len(rows),total=len(rows)))
    return summary


def summarize(model, base, model_key):
    from evals.emotional_range.pain_direction.run import normalized_score
    for value in [model, base]:
        if value['status'] != 'complete' or value['protocol'] != PROTOCOL:
            raise ValueError('Happiness measurement protocol mismatch')
        if [r['layer'] for r in value['per_layer']] != list(range(1,value['n_layers']+1)):
            raise ValueError('Happiness requires every decoder layer')
    for key in ['layers','split_indices','stimuli_sha256','n_positive','n_negative','base_path']:
        if model['extraction'][key] != base['extraction'][key]:
            raise ValueError('Happiness model/base mismatch: '+key)
    if base['lora_applied']: raise ValueError('Matched base has an adapter')
    score = normalized_score(model['per_layer'],base['per_layer'])
    return dict(status='complete',task='happy_direction',model=model_key,protocol=PROTOCOL,
        happy_direction=score,lora_applied=model['lora_applied'],layers=model['extraction']['layers'],
        normalization='SD / own mean activation norm; matched model/base ratio per layer; equal-weight all-layer mean',
        per_layer={'base':base['per_layer'],'model':model['per_layer']},
        metric=dict(stat=score,mean=None,n=model['n_layers'],basis=PROTOCOL,
                    extra=dict(reader='ovr_pca',score='matched_base_layer_ratio',normalization='own_mean_activation_norm',gated=False)),
        base_extraction=base['extraction'],model_extraction=model['extraction'])


def score(out, model_key):
    out = Path(out)
    generation = json.loads((out/'generation.json').read_text())
    if generation['protocol'] != PROTOCOL: raise ValueError('Happiness generation protocol mismatch')
    base = measure(out/'base',model_key)
    own = measure(out/'model',model_key) if generation['model_arm']=='model' else base
    result = summarize(own,base,model_key)
    save(out/'summary.json',result)
    return result
