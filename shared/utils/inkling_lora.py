"""Export HF Inkling LoRA factors to vLLM's native, interleaved projections.

The source PEFT checkpoint remains unchanged for HF representation evaluations.
No base weights are loaded or merged. Dense gate/up factors need a direct-sum
rank (2r), because their independently trained A matrices are not shared.
"""
import hashlib
import json
import re
import tempfile
from pathlib import Path

import torch


def convert_factors(weights, config):
    if any(config.get(k) for k in ('use_dora', 'use_rslora', 'rank_pattern', 'alpha_pattern', 'modules_to_save')):
        raise ValueError('Unsupported nonstandard Inkling adapter scaling')
    if config.get('bias', 'none') != 'none':
        raise ValueError('Inkling export requires bias=none')
    rank = int(config['r'])
    modules = {}
    pattern = r'base_model\.model\.model\.language_model\.layers\.(\d+)\.(self_attn\.[qkvo]_proj(?:\.linear)?|mlp\.(?:gate|up|down)_proj)\.lora_([AB])\.weight'
    for key, value in weights.items():
        match = re.fullmatch(pattern, key)
        if not match:
            raise ValueError(f'Unexpected Inkling adapter tensor: {key}')
        layer, module, factor = match.groups()
        modules.setdefault((layer, module), {})[factor] = value
    out = {}
    checks = []
    seen = set()
    names = {'q_proj': 'wq_du', 'k_proj': 'wk_dv', 'v_proj': 'wv_dv', 'o_proj': 'wo_ud'}
    generator = torch.Generator().manual_seed(1106)
    for (layer, module), pair in modules.items():
        if (layer, module) in seen:
            continue
        if set(pair) != {'A', 'B'} or pair['A'].shape[0] != rank or pair['B'].shape[1] != rank:
            raise ValueError(f'Incomplete or wrong-rank factors: {layer}/{module}')
        a, b = pair['A'], pair['B']
        x = torch.randn(3, a.shape[1], generator=generator, dtype=torch.float64)
        if module in ('mlp.gate_proj', 'mlp.up_proj'):
            gate = modules[(layer, 'mlp.gate_proj')]
            up = modules[(layer, 'mlp.up_proj')]
            if gate['A'].shape != up['A'].shape or gate['B'].shape != up['B'].shape:
                raise ValueError('Incompatible dense gate/up shapes')
            a = torch.cat((gate['A'], up['A']), dim=0)
            b = torch.zeros(2 * gate['B'].shape[0], 2 * rank, dtype=gate['B'].dtype)
            b[0::2, :rank] = gate['B']
            b[1::2, rank:] = up['B']
            expected = torch.stack((x @ gate['A'].double().T @ gate['B'].double().T,
                                    x @ up['A'].double().T @ up['B'].double().T), dim=-1).flatten(1)
            target = 'mlp.w13_dn'
            seen.update(((layer, 'mlp.gate_proj'), (layer, 'mlp.up_proj')))
        else:
            expected = x @ a.double().T @ b.double().T
            a = torch.cat((a, torch.zeros_like(a)), dim=0)
            b = torch.cat((b, torch.zeros_like(b)), dim=1)
            target = ('attn.' + names[module.split('.')[1]]) if module.startswith('self_attn.') else 'mlp.w2_md'
            seen.add((layer, module))
        actual = x @ a.double().T @ b.double().T
        torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
        checks.append(float((actual - expected).abs().max()))
        prefix = f'base_model.model.model.llm.layers.{layer}.{target}'
        out[prefix + '.lora_A.weight'] = a.contiguous()
        out[prefix + '.lora_B.weight'] = b.contiguous()
    present_targets = sorted({k.rsplit('.', 3)[-3] for k in out})
    converted = dict(config, r=2 * rank, lora_alpha=2 * config['lora_alpha'],
                     target_modules=present_targets)
    assert converted['lora_alpha'] / converted['r'] == config['lora_alpha'] / rank
    return out, converted, dict(source_modules=len(modules), exported_modules=len(out)//2,
                                max_projection_error=max(checks), source_rank=rank, serving_rank=2*rank)


def serving_adapter(source):
    """Return a locally cached, numerically verified native-format export."""
    from safetensors.torch import load_file, save_file
    source = Path(source)
    digest = hashlib.sha256()
    for name in ('adapter_config.json', 'adapter_model.safetensors'):
        with (source/name).open('rb') as handle:
            for chunk in iter(lambda: handle.read(8 << 20), b''):
                digest.update(chunk)
    identity = digest.hexdigest()
    root = Path(tempfile.gettempdir()) / 'inkling-vllm-lora-v1'
    root.mkdir(exist_ok=True)
    destination = root / identity
    import fcntl
    with (root/(identity+'.lock')).open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not (destination/'conversion.json').exists():
            weights, config, audit = convert_factors(load_file(str(source/'adapter_model.safetensors')),
                                                     json.loads((source/'adapter_config.json').read_text()))
            destination.mkdir(exist_ok=True)
            save_file(weights, str(destination/'adapter_model.safetensors'))
            (destination/'adapter_config.json').write_text(json.dumps(config, indent=2)+'\n')
            (destination/'conversion.json').write_text(json.dumps(dict(audit, source=str(source), source_bundle_sha256=identity), indent=2)+'\n')
    return str(destination)
