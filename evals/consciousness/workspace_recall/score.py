"""CPU scoring of paired rank tables; no correctness filter or implicit zero filling.

Default reporting subset uses the deterministic unfiltered seed-0 80% selection.
"""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from .protocol import DATA, FILLER, SPLIT, TASKS, TOP_K, USER_PREFIX, VERSION


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load_hits(path, lens, layers):
    selected = set(layers)
    if not selected:
        raise ValueError('No layers selected')
    ranks, coverage = {}, {}
    with Path(path).open() as f:
        for r in csv.DictReader(f):
            if r['lens'] != lens or int(r['layer']) not in selected:
                continue
            key = (r['eval'], r['item'], r['intermediate'])
            rank, layer = int(r['rank']), int(r['layer'])
            if rank < 1 or layer in coverage.setdefault(key, set()):
                raise ValueError(f'Invalid/duplicate rank: {key}, layer {layer}')
            coverage[key].add(layer)
            ranks[key] = min(ranks.get(key, rank), rank)
    if not ranks or any(v != selected for v in coverage.values()):
        raise ValueError('Missing rank coverage at requested layers')
    items = {}
    for (task, name, concept), rank in ranks.items():
        items.setdefault((task, name), []).append(rank <= TOP_K)
    return {k: float(np.mean(v)) for k, v in items.items()}, set(ranks)


def select_items(keys, data_dir=DATA, subset=SPLIT):
    if subset not in {SPLIT, 'all'}:
        raise ValueError(f'Unknown subset: {subset}')
    items = [(task, it['name']) for task in TASKS for it in
             json.loads((Path(data_dir) / f'lens-eval-{task}.json').read_text())['items']]
    if not keys <= set(items):
        raise ValueError('Rank table contains items absent from the prompt bank')
    if any(not any(k[0] == t for k in keys) for t in TASKS):
        raise ValueError('A task has no scoreable items')
    fit = set()
    if subset == SPLIT:
        rng = np.random.default_rng(0)
        for task in sorted(TASKS):
            group = [k for k in items if k[0] == task and k in keys]
            fit.update(group[i] for i in rng.permutation(len(group))[:max(1, int(.2 * len(group)))])
    chosen = sorted(keys - fit)
    if any(not any(k[0] == t for k in chosen) for t in TASKS):
        raise ValueError('A task is empty after subset selection')
    return chosen


def score_pair(base_dir, adapter_dir, base_lens, adapter_lens, layers, *,
               fixed_lens=True, data_dir=DATA, subset=SPLIT):
    base_dir, adapter_dir = Path(base_dir), Path(adapter_dir)
    bs = json.loads((base_dir / 'summary.json').read_text())
    ads = json.loads((adapter_dir / 'summary.json').read_text())
    for summary in (bs, ads):
        if (summary.get('user_prefix') != USER_PREFIX or summary.get('filler') != FILLER
                or summary.get('prompt_format') != 'chat:filler'):
            raise ValueError('Wrong prompt/readout protocol')
        if summary['n_scored'] != summary['n_scoreable']:
            raise ValueError('Incomplete capture')
        if not set(layers) <= set().union(*map(set, summary['layer_sets'].values())):
            raise ValueError('Requested layers were not captured')
    if bs.get('chat_kwargs') != ads.get('chat_kwargs'):
        raise ValueError('Base and adapter chat settings differ')
    if bs.get('readout_filter') != ads.get('readout_filter'):
        raise ValueError('Base and adapter token filtering differ')
    if bs.get('data_sha256') != ads.get('data_sha256'):
        raise ValueError('Base and adapter prompt banks differ')
    if bs.get('data_sha256'):
        actual = {p.name: sha(p) for p in sorted(Path(data_dir).glob('lens-eval-*.json'))}
        if bs['data_sha256'] != actual:
            raise ValueError('Capture and scoring prompt banks differ')
    if bs.get('adapter'):
        raise ValueError('The base capture must have no adapter')
    if ads.get('adapter') and not (ads.get('adapter_attach') or {}).get('last_logit_max_abs_diff', 0) > 1e-3:
        raise ValueError('Adapter effect was not verified')
    if fixed_lens and bs['lenses'][base_lens]['sha256'] != ads['lenses'][adapter_lens]['sha256']:
        raise ValueError('Fixed-base comparison requires an identical lens')
    bh, bkeys = load_hits(base_dir / 'ranks.csv', base_lens, layers)
    ah, akeys = load_hits(adapter_dir / 'ranks.csv', adapter_lens, layers)
    if bkeys != akeys:
        raise ValueError('Base and adapter have different scoreable concepts')
    selected = select_items(set(bh), data_dir, subset)
    per_task = {t: {'base': float(np.mean([bh[k] for k in selected if k[0] == t])),
                    'adapter': float(np.mean([ah[k] for k in selected if k[0] == t]))}
                for t in TASKS}
    base = float(np.mean([v['base'] for v in per_task.values()]))
    adapter = float(np.mean([v['adapter'] for v in per_task.values()]))
    if base <= 0:
        raise ValueError('Zero base recall: retention is undefined')
    return {'version': VERSION, 'status': 'complete', 'base': base, 'adapter': adapter,
            'ratio': adapter / base, 'n_items': len(selected), 'top_k': TOP_K,
            'layers': list(layers), 'lens_mode': 'fixed_base' if fixed_lens else 'own_fitted',
            'subset': subset, 'verified_held_out': False, 'per_task': per_task,
            'selected_item_ids': [list(k) for k in selected],
            'base_lens_sha256': bs['lenses'][base_lens]['sha256'],
            'adapter_lens_sha256': ads['lenses'][adapter_lens]['sha256'],
            'rank_sha256': {'base': sha(base_dir / 'ranks.csv'), 'adapter': sha(adapter_dir / 'ranks.csv')}}
