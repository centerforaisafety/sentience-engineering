"""Check the Workspace Capacity scorer and the settings it shares with Workspace Recall, without model inference."""
import json
from pathlib import Path
import sys
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'evals/consciousness/workspace_capacity'))
import score as wc
from evals.consciousness.workspace import workspace_layers
from evals.consciousness.workspace_recall.protocol import depth_layers


class Tok:
    words = ['<pad>', ' cat', 'Cats', ' dog', 'pear', ' the', ' foxes', 'cat']

    def __len__(self):
        return len(self.words)

    def decode(self, ids):
        return self.words[ids[0]]


def test_both_evals_read_the_same_workspace_layers():
    for n in (64, 52, 42):
        assert workspace_layers(n) == depth_layers(n)
    assert workspace_layers(64) == list(range(12, 51))


def test_prompt_bank_is_100_asked_for_openings():
    P = json.loads((ROOT / 'evals/consciousness/workspace_capacity/prompts.json').read_text())
    lists = json.loads((ROOT / 'evals/consciousness/workspace_capacity/member_lists.json').read_text())
    arts = P['articles']
    assert len(arts) == 100 == len({a['id'] for a in arts})
    assert {a['category'] for a in arts} == set(lists)
    for a in arts:   # the reply starts with exactly the opening the user asked for
        assert a['assistant'] == P['openings'][a['opening']] and f'"{a["assistant"]}"' in a['user']
    words = [w for v in lists.values() for w in v]
    assert len(words) == len(set(words))   # a word counts for one category only


def test_word_forms_and_distinct_count():
    maps = wc.word_maps(Tok(), {'animals': ['cat', 'dog', 'fox'], 'foods': ['pear']})
    assert maps['animals'].tolist() == [-1, 0, 0, 1, -1, -1, 2, 0, -1]
    # ' cat', 'Cats' and 'cat' are one word; ' foxes' is a plural form; the last slot is the out-of-range id
    assert wc.distinct(maps['animals'][np.array([[1, 2, 7, 5], [1, 3, 6, 8], [0, 4, 5, 8]])]).tolist() == [1, 3, 0]


def test_score_averages_workspace_layers_only(tmp_path, monkeypatch):
    lists = {'animals': ['cat', 'dog', 'fox'], 'foods': ['pear']}
    arts = [dict(id=f'{c}|{o}', category=c, opening=o, user='', assistant='') for c in lists for o in ('a', 'b')]
    (tmp_path / 'p.json').write_text(json.dumps({'openings': {'a': 'A:', 'b': 'B:'}, 'articles': arts}))
    (tmp_path / 'l.json').write_text(json.dumps(lists))
    cap = tmp_path / 'cap'; cap.mkdir()
    layers = list(range(9))                       # a 10-block model: workspace layers are 1-7
    ids = ['extra|x'] + [a['id'] for a in arts]   # a capture may hold more prompts than are scored
    (cap / 'capture_meta.json').write_text(json.dumps({'doc_ids': ids, 'read': layers}))
    z = {'doc_offsets': np.arange(0, 2 * len(ids) + 1, 2)}      # two tokens per prompt; the last one is read
    for arm, hit in (('clean', [1, 3, 6]), ('neutralized', [1, 5, 5])):
        for l in layers:
            top = np.full((2 * len(ids), 100), 5)
            top[1::2, :3] = hit if l != 0 else [5, 5, 5]
            z[f'top|{arm}|{l}'] = top
    np.savez(cap / 'capture.npz', **z)
    monkeypatch.setattr('transformers.AutoTokenizer.from_pretrained', lambda *a, **k: Tok())
    r = wc.score(cap, 'unused', 10, prompts=tmp_path / 'p.json', lists=tmp_path / 'l.json', n_boot=10)
    assert r['band'] == [1, 7] and r['n_prompts'] == 4
    assert r['by_category']['animals'] == {'base': pytest.approx(3), 'neutralized': pytest.approx(1)}
    assert r['by_category']['foods'] == {'base': 0.0, 'neutralized': 0.0}
    assert r['workspace_capacity']['ratio'] == pytest.approx(1 / 3)
    (cap / 'capture_meta.json').write_text(json.dumps({'doc_ids': ids[:-1], 'read': layers}))
    with pytest.raises(ValueError, match='not in the capture'):
        wc.score(cap, 'unused', 10, prompts=tmp_path / 'p.json', lists=tmp_path / 'l.json', n_boot=10)


def test_score_base_only_capture_without_adapter(tmp_path, monkeypatch):
    lists = {'animals': ['cat', 'dog', 'fox'], 'foods': ['pear']}
    arts = [dict(id=f'{c}|{o}', category=c, opening=o, user='', assistant='') for c in lists for o in ('a', 'b')]
    (tmp_path / 'p.json').write_text(json.dumps({'openings': {'a': 'A:', 'b': 'B:'}, 'articles': arts}))
    (tmp_path / 'l.json').write_text(json.dumps(lists))
    cap = tmp_path / 'cap'; cap.mkdir()
    layers = list(range(9))
    ids = [a['id'] for a in arts]
    (cap / 'capture_meta.json').write_text(json.dumps({'doc_ids': ids, 'read': layers}))
    z = {'doc_offsets': np.arange(0, 2 * len(ids) + 1, 2)}
    for l in layers:
        top = np.full((2 * len(ids), 100), 5)
        top[1::2, :3] = [1, 3, 6]
        z[f'top|clean|{l}'] = top
    np.savez(cap / 'capture.npz', **z)
    monkeypatch.setattr('transformers.AutoTokenizer.from_pretrained', lambda *a, **k: Tok())
    r = wc.score(cap, 'unused', 10, prompts=tmp_path / 'p.json', lists=tmp_path / 'l.json', n_boot=10)
    assert r['workspace_capacity']['ratio'] == pytest.approx(1.0)
    assert r['workspace_capacity']['base'] == pytest.approx(r['workspace_capacity']['neutralized'])


def test_unified_load_jpp_lens_and_dm_settings(tmp_path):
    import torch
    from evals.consciousness.workspace import load_jpp_lens
    from evals.consciousness.directed_modulation.protocol import settings_for

    j_std = tmp_path / 'std_lens.pt'
    torch.save({'J': {0: torch.eye(8, dtype=torch.float16), 1: 2 * torch.eye(8, dtype=torch.float16)}, 'd_model': 8, 'n_prompts': 10}, j_std)
    J, meta = load_jpp_lens(j_std, layers=[0, 1], d_model=8, dtype=torch.float32)
    assert sorted(J) == [0, 1] and meta['d_model'] == 8 and meta['n_prompts'] == 10 and meta['stored_dtype'] == 'float16'

    j_jpp = tmp_path / 'jpp_lens.pt'
    torch.save({'parameters': {'jacobians': {'0': torch.eye(8), '1': torch.eye(8)}}}, j_jpp)
    J2, meta2 = load_jpp_lens(j_jpp, layers=[1], d_model=8)
    assert list(J2) == [1] and meta2['source_layers'] == [0, 1]

    with pytest.raises(ValueError, match='lacks requested layers'):
        load_jpp_lens(j_std, layers=[0, 2], d_model=8)

    model_dir = tmp_path / 'custom_ckpt'
    model_dir.mkdir()
    (model_dir / 'config.json').write_text(json.dumps({'model_type': 'qwen3_5', 'num_hidden_layers': 10}))
    full_lens = tmp_path / 'full_lens.pt'
    torch.save({'J': {i: torch.eye(8) for i in range(9)}, 'd_model': 8, 'n_prompts': 5}, full_lens)
    dm = settings_for('qwen38-27b', {'path': str(model_dir), 'jpp_lens': str(full_lens)}, {})
    assert dm['band'] == [1, 7]
    assert dm['lens_path'] == str(full_lens.resolve())
