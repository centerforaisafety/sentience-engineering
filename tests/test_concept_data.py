import json
from pathlib import Path
import pytest
import torch

from train.train import (
    CUES,
    SubspaceAnchor,
    completion_cue,
    prepare_concept_data,
    story_body,
    summary_basis,
)


@pytest.fixture
def bank(tmp_path):
    emotion, mental = CUES
    concepts = {}
    for i in range(10):
        cue = mental if i < 4 else emotion
        concepts[f"c{i}"] = [{"id": str(j), "scenario": f"concept{i} story{j}. {cue}"} for j in range(30)]
    neutrals = [f"neutral story {j}. {mental}" for j in range(40)]
    p = tmp_path / "bank.json"
    p.write_text(json.dumps({"concepts": concepts, "neutral": neutrals}))
    return p


@pytest.mark.parametrize("k", [4, 6, 10])
def test_prepare_concept_data_counts_and_cues(bank, k):
    names = [f"c{i}" for i in range(k)]
    groups, rows = prepare_concept_data(
        {
            "concept_bank_file": str(bank),
            "mental_state_groups": names,
            "samples_per_concept": 25,
            "match_neutral_cues": True,
        }
    )
    assert len(groups) == k
    assert len(rows) == 25 * k
    for g in groups:
        assert len(g["positive"]) == 25
        assert len(g["neutral"]) == 40
        assert {completion_cue(t) for t in g["positive"] + g["neutral"]} == {g["completion_cue"]}


def test_summary_basis_orthonormal_and_differentiable():
    torch.manual_seed(4)
    pos = []
    neg = []
    for i in range(10):
        n = torch.randn(40, 24)
        p = torch.randn(25, 24)
        p[:, i] += 4.0
        pos.append(p)
        neg.append(n)
    u = summary_basis(pos, neg, rank=10)
    torch.testing.assert_close(u.T @ u, torch.eye(10), atol=1e-5, rtol=1e-5)
    a = (torch.cat(neg, dim=0).double() @ u.double()).mean(0).float()
    h = torch.randn(3, 24, requires_grad=True)
    q = h @ u - a
    loss = q.square().sum(1).mean()
    torch.testing.assert_close(torch.autograd.grad(loss, h)[0], 2 * q @ u.T / 3)
