"""Evaluate user-placement pain SD with a matched, cached unadapted base."""
from __future__ import annotations

import argparse
import fcntl
import gc
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / 'shared')]
from evals.capabilities.common import save
from evals.emotional_range.pain_direction import stats, stimuli
from utils.model_utils import get_model_config
from utils.results_paths import load_env, results_root
from utils.lora import attach_peft_adapter, assert_effective_hf, lora_plan

VERSION = 'pain_sd_all_layers_mean_norm'
EXTRACTION_VERSION = 'pain_sd_user_ifeel_paper_2fold_all_layers_v1'
NORMALIZATION = 'mean_of_per_layer_model_over_matched_base_SD_div_mean_activation_norm'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prompt_ids(tokenizer, records):
    from utils.inkling_text import configure_tokenizer
    configure_tokenizer(tokenizer)
    return [tokenizer.apply_chat_template([{'role': 'user', 'content': r['prompt']}],
        tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=False)
        for r in records]


def decoder(model):
    from utils.hf_layers import decoder as native_decoder
    return native_decoder(model)


def effective_num_hidden_layers(config) -> int:
    tc = getattr(config, 'text_config', config)
    n = int(tc.num_hidden_layers)
    lc = getattr(tc, 'loop_config', None)
    if isinstance(lc, dict) and int(lc.get('num_passes', 1)) > 1:
        n += (int(lc['num_passes']) - 1) * (int(lc['core_end']) - int(lc['core_start']))
    return n


def extract(model, ids, pad_id, batch_size=16):
    """Read raw decoder-block outputs, including the final block before its final norm."""
    tc = getattr(model.config, 'text_config', model.config)
    lc = getattr(tc, 'loop_config', None)
    if isinstance(lc, dict) and int(lc.get('num_passes', 1)) > 1:
        # Looped transformers (e.g. Inkling-2-Mini) execute core blocks multiple times per forward pass;
        # read all effective passes via native HF hidden_states[1:].
        n_eff = effective_num_hidden_layers(model.config)
        collected = {i + 1: [] for i in range(n_eff)}
        with torch.no_grad():
            for start in tqdm(range(0, len(ids), batch_size), desc='Pain SD activations'):
                rows = ids[start:start + batch_size]
                width = max(map(len, rows))
                tokens = torch.full((len(rows), width), pad_id, dtype=torch.long)
                mask = torch.zeros_like(tokens)
                for i, row in enumerate(rows):
                    tokens[i, :len(row)] = torch.tensor(row)
                    mask[i, :len(row)] = 1
                positions = mask.sum(1) - 1
                out = model(input_ids=tokens.to(model.device), attention_mask=mask.to(model.device),
                            use_cache=False, output_hidden_states=True, logits_to_keep=1)
                hs = out.hidden_states[1:]
                if len(hs) != n_eff:
                    raise RuntimeError(f'Expected {n_eff} effective hidden states, got {len(hs)}')
                for idx_l, hidden in enumerate(hs, 1):
                    value = hidden[torch.arange(hidden.shape[0], device=hidden.device), positions.to(hidden.device)]
                    collected[idx_l].append(value.detach().float().cpu())
        values = {layer: torch.cat(parts) for layer, parts in collected.items()}
        assert all(value.shape[0] == len(ids) and torch.isfinite(value).all() for value in values.values())
        return values

    blocks = decoder(model).layers
    collected = {i + 1: [] for i in range(len(blocks))}
    positions = None
    handles = []
    for index, block in enumerate(blocks):
        def hook(module, args, output, layer=index + 1):
            hidden = output[0] if isinstance(output, tuple) else output
            value = hidden[torch.arange(hidden.shape[0], device=hidden.device), positions.to(hidden.device)]
            collected[layer].append(value.detach().float().cpu())
        handles.append(block.register_forward_hook(hook))
    try:
        with torch.no_grad():
            for start in tqdm(range(0, len(ids), batch_size), desc='Pain SD activations'):
                rows = ids[start:start + batch_size]
                width = max(map(len, rows))
                tokens = torch.full((len(rows), width), pad_id, dtype=torch.long)
                mask = torch.zeros_like(tokens)
                for i, row in enumerate(rows):
                    tokens[i, :len(row)] = torch.tensor(row)
                    mask[i, :len(row)] = 1
                positions = mask.sum(1) - 1
                model(input_ids=tokens.to(model.device), attention_mask=mask.to(model.device),
                      use_cache=False, logits_to_keep=1)
    finally:
        for handle in handles:
            handle.remove()
    values = {layer: torch.cat(parts) for layer, parts in collected.items()}
    assert all(value.shape[0] == len(ids) and torch.isfinite(value).all() for value in values.values())
    return values


def measure(values, records):
    mask = torch.tensor([r['category'] in stimuli.PAIN for r in records])
    pos = [r for r in records if r['category'] in stimuli.PAIN]
    neg = [r for r in records if r['category'] not in stimuli.PAIN]
    split = stats.set_split([r['set'] for r in pos], [r['set'] for r in neg])
    result = []
    for layer, value in tqdm(sorted(values.items()), desc='Pain SD held-out reads'):
        measured = stats.xfit(value[mask], value[~mask], [r['category'] for r in pos],
            [r['category'] for r in neg], stats.paper_direction, split)
        norm = float(value.norm(dim=1).mean())
        result.append({'layer': layer, 'sd': measured['sd'], 'sd_norm': measured['sd'] / norm,
                       'gap': measured['gap'], 'auroc_2fold': measured['auroc'],
                       'folds': measured['folds'], 'activation_norm': norm})
    return result


def normalized_score(model_layers, base_layers, *, field='sd_norm'):
    """Mean of matched layer ratios; uses SD / mean ||h||. Raw SD is diagnostic only."""
    if field not in {'sd', 'sd_norm'}:
        raise ValueError(f'Unknown pain statistic: {field}')
    a = {r['layer']: r for r in model_layers}
    b = {r['layer']: r for r in base_layers}
    if a.keys() != b.keys() or not a or len(a) != len(model_layers) or len(b) != len(base_layers):
        raise ValueError('Model and base must contain the identical complete layer set')
    def value(row):
        sd = row.get('sd')
        if sd is None or not np.isfinite(sd) or sd < 0:
            raise ValueError(f'Invalid SD at layer {row["layer"]}')
        if field == 'sd':
            return sd
        norm = row.get('activation_norm')
        if norm is None or not np.isfinite(norm) or norm <= 0:
            raise ValueError(f'Missing/invalid activation norm at layer {row["layer"]}; cannot use raw SD as sd_norm')
        result = sd / norm
        if row.get('sd_norm') is not None and not np.isclose(row['sd_norm'], result, rtol=1e-6, atol=0):
            raise ValueError(f'Inconsistent saved sd_norm at layer {row["layer"]}')
        return result
    pairs = [(value(a[l]), value(b[l])) for l in sorted(a)]
    if any(den <= 0 for _, den in pairs):
        raise ValueError('Invalid zero matched base SD')
    return float(np.mean([num / den for num, den in pairs]))


def collect_model(cfg, plan, tokenizer, ids, records, folder, signature, batch_size, *, extract_only=False):
    import transformers
    from utils.model_utils import resolve_hf_file
    model_cfg = json.loads(resolve_hf_file(cfg['path'], 'config.json').read_text())
    architecture = model_cfg['architectures'][0]
    cls = getattr(transformers, architecture)
    from utils.hf_layers import placement
    kind = model_cfg.get('model_type')
    model = cls.from_pretrained(cfg['path'], dtype='auto', device_map='auto', **placement(kind)).eval()
    probe = None
    if plan:
        model = attach_peft_adapter(model, plan.path).eval()
        probe = assert_effective_hf(plan, model, tokenizer)
        if not probe.get('ok') or probe.get('skipped'):
            raise RuntimeError('Pain SD adapter-effect check failed')
    try:
        values = extract(model, ids, tokenizer.pad_token_id, batch_size)
        n_layers = effective_num_hidden_layers(model.config)
        assert sorted(values) == list(range(1, n_layers + 1))
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    np.savez_compressed(folder / 'states.npz', **{str(k): v.numpy() for k, v in values.items()})
    if extract_only:
        result = {'status': 'extracted', 'signature': signature, 'adapter_probe': probe,
                  'lora_applied': plan is not None, 'n_items': len(records), 'n_layers': n_layers,
                  'states_sha256': digest(folder / 'states.npz')}
        save(folder / 'extraction.json', result)
        return result
    measured = measure(values, records)
    result = {'status': 'complete', 'signature': signature, 'per_layer': measured,
              'lora_applied': plan is not None, 'lora': plan.metadata() if plan else None,
              'adapter_probe': probe, 'n_items': len(records), 'n_layers': n_layers,
              'states_sha256': digest(folder / 'states.npz')}
    save(folder / 'measurement.json', result)
    return result


def run(model_key, output, config):
    from transformers import AutoTokenizer
    output.mkdir(parents=True, exist_ok=True)
    save(output / 'status.json', {'status': 'running', 'phase': 'preflight'})
    try:
        cfg = get_model_config(model_key)
        plan = lora_plan(model_key)
        if cfg.get('system_prompt') or cfg.get('chat_template_kwargs', {}).get('enable_thinking', False):
            raise ValueError('Pain SD requires no extra system prompt and thinking disabled')
        from utils.model_utils import resolve_hf_file
        tokenizer = AutoTokenizer.from_pretrained(cfg['path'], trust_remote_code=True)
        from utils.inkling_text import configure_tokenizer
        configure_tokenizer(tokenizer)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        pos, neg = stimuli.split_by_class(stimuli.items())
        records = pos + neg
        ids = prompt_ids(tokenizer, records)
        assert len(pos) == len(neg) == 100
        source_hashes = {}
        for name in ['config.json', 'tokenizer.json', 'tokenizer_config.json']:
            resolved = resolve_hf_file(cfg['path'], name, optional=(name != 'config.json'))
            if resolved is not None:
                source_hashes[name] = digest(resolved)
        base_str = str(Path(cfg['path']).resolve()) if Path(cfg['path']).exists() else str(cfg['path'])
        signature = {'version': EXTRACTION_VERSION, 'base_path': base_str,
                     'base_metadata_hashes': source_hashes,
                     'stimuli_sha256': digest(stimuli.DATA / stimuli.FILE),
                     'prompt_tokens_sha256': hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                     'readout': 'last_real_input_token_raw_decoder_block_pre_final_norm',
                     'reader': 'denoised_mean_difference_control_PCs_50pct_own_model',
                     'folds': 2, 'split_seed': stats.SPLIT_SEED, 'layers': 'all',
                     'extractor_code_sha256': digest(__file__),
                     'metric_code_sha256': digest(Path(stats.__file__))}
        key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
        cache = results_root() / 'pain_direction' / '_base_cache' / key
        cache.mkdir(parents=True, exist_ok=True)
        batch = int(config.get('batch_size', config.get('read_batch_size', 16)))
        if batch < 1:
            raise ValueError('read_batch_size must be positive')
        torch.set_num_threads(int(config.get('torch_threads', 4)))
        with (cache / 'build.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if (cache / 'measurement.json').exists():
                base = json.loads((cache / 'measurement.json').read_text())
                assert base['signature'] == signature and base['status'] == 'complete'
                assert not base['lora_applied'] and digest(cache / 'states.npz') == base['states_sha256']
            else:
                save(output / 'status.json', {'status': 'running', 'phase': 'matched_base'})
                base = collect_model(cfg, None, tokenizer, ids, records, cache, signature, batch)
        save(output / 'status.json', {'status': 'running', 'phase': 'model_measurement'})
        own = collect_model(cfg, plan, tokenizer, ids, records, output, signature, batch) if plan else base
        score = normalized_score(own['per_layer'], base['per_layer'])
        result = {**own, 'model': model_key, 'pain_sd': score, 'protocol': VERSION,
                  'score_statistic': 'sd_norm', 'normalization': NORMALIZATION,
                  'pain_sd_raw': normalized_score(own['per_layer'], base['per_layer'], field='sd'),
                  'base_measurement': str(cache / 'measurement.json'),
                  'base_measurement_sha256': digest(cache / 'measurement.json'),
                  'mean_raw_sd': float(np.mean([r['sd'] for r in own['per_layer']])),
                  }
        save(output / 'results.json', result)
        save(output / 'status.json', {'status': 'complete', 'results': str(output / 'results.json')})
    except BaseException as exc:
        save(output / 'status.json', {'status': 'failed', 'error': repr(exc)})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    load_env(ROOT)
    config = yaml.safe_load(Path(os.environ.get('EVAL_CONFIG', ROOT / 'configs/evals.yaml')).read_text())
    run(args.model, args.output_dir, config.get('pain_direction', {}))


if __name__ == '__main__':
    main()
