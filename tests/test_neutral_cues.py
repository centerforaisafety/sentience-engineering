import json
import pytest
import torch

from train.train import (
    CUES,
    SubspaceAnchor,
    completion_cue,
    matched_neutrals,
    prepare_concept_data,
    story_body,
    summary_basis,
)


def test_matching_changes_only_neutral_suffix(tmp_path):
    emotion, mental = CUES
    bank = {
        "concepts": {
            name: [{"id": str(i), "scenario": f"You see {name} event {i}. {cue}"} for i in range(4)]
            for name, cue in [("attention", mental), ("happiness", emotion)]
        },
        "neutral": [f"You rinse bowl {i}. {mental}" for i in range(6)],
    }
    p = tmp_path / "bank.json"
    p.write_text(json.dumps(bank))
    groups, rows = prepare_concept_data(
        {
            "concept_bank_file": str(p),
            "mental_state_groups": ["attention", "happiness"],
            "samples_per_concept": 4,
            "match_neutral_cues": True,
        }
    )
    assert len(rows) == 8
    for g in groups:
        assert {completion_cue(t) for t in g["positive"] + g["neutral"]} == {g["completion_cue"]}
        assert [story_body(t) for t in g["neutral"]] == [story_body(t) for t in bank["neutral"]]


def test_cue_matched_subspace_loss_and_brightening_offset():
    gen = torch.Generator().manual_seed(11)
    anchor = SubspaceAnchor(layers=[1, 2], rank=2, match_neutral_cues=True)
    pos_by_layer = {1: [], 2: []}
    neg_by_layer = {1: [], 2: []}
    for i, cue in enumerate(CUES):
        for layer in (1, 2):
            neutral = torch.randn(8, 3, generator=gen) * 0.01 + torch.tensor([5.0, 0.0, 2.0]) * (i + 1)
            positive = neutral.clone()
            positive[:, i] += 1.0 + i
            neg_by_layer[layer].append(neutral)
            pos_by_layer[layer].append(positive)

    for depth, layer in enumerate((1, 2)):
        u = summary_basis(pos_by_layer[layer], neg_by_layer[layer], rank=2)
        anchor.basis[depth] = u
        anchor.basis_initial[depth] = u.clone()
        for i, cue in enumerate(CUES):
            anchor.cue_anchors.setdefault(cue, {})[depth] = (neg_by_layer[layer][i].double().mean(0) @ u.double()).float()
        anchor.sigma_sq[depth] = 1.0

    # Neutral mean of each cue hits zero loss under cue-matched anchors.
    h_neutral = torch.stack(
        [torch.stack([neg_by_layer[L][0].mean(0), neg_by_layer[L][1].mean(0)]) for L in (1, 2)]
    ).requires_grad_()
    loss, _ = anchor.loss(h_neutral, cue_keys=list(CUES))
    assert loss.item() < 1e-10
    assert torch.autograd.grad(loss, h_neutral)[0].abs().max() < 1e-5
    with pytest.raises(ValueError, match="completion cue"):
        anchor.loss(h_neutral, cue_keys=None)
