"""OutputRetainer forwards preserve unpadded CE and exact gradients."""

import copy
import json
from types import SimpleNamespace
import pytest
import torch

from train.train import OutputRetainer, output_token_loss


class RecurrentToy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace()
        self.embedding = torch.nn.Embedding(17, 5)
        self.embedding.requires_grad_(False)
        self.adapter = torch.nn.Parameter(torch.full((5,), 0.13))
        self.head = torch.nn.Linear(5, 17, bias=False)
        self.head.requires_grad_(False)
        self.seen = []

    def get_output_embeddings(self):
        return self.head

    def forward(self, input_ids, attention_mask, **kwargs):
        self.seen.append((input_ids.detach().clone(), attention_mask.detach().clone()))
        hidden = self.embedding(input_ids) * (1 + self.adapter)
        hidden = hidden.cumsum(dim=1)
        return SimpleNamespace(hidden_states=(hidden,))


@pytest.mark.parametrize("limit", [8, 32])
def test_retainer_matches_unpadded_oracle(tmp_path, limit):
    torch.manual_seed(41)
    model = RecurrentToy()
    oracle = copy.deepcopy(model)
    ids = [2, 3, 4, 5, 6, 7, 8, 9]
    positions = [3, 4, 6, 7]
    row = {
        "id": "fixture",
        "messages": [{"role": "user", "content": "fixture"}],
        "text": "fixture",
        "input_ids": ids,
        "assistant_target_positions": positions,
    }
    path = tmp_path / "rows.jsonl"
    path.write_text(json.dumps(row) + "\n")
    retainer = OutputRetainer(path, weight=0.1, max_length=limit, seed=0)
    before = torch.get_rng_state().clone()
    stats = retainer.backward(model, count=2, step=0)
    assert torch.equal(before, torch.get_rng_state())
    assert all(x.tolist() == [ids] and torch.all(mask == 1) for x, mask in model.seen)

    enc = {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones(1, len(ids), dtype=torch.long)}
    read = torch.tensor([t - 1 for t in positions])
    target = torch.tensor([ids[t] for t in positions])
    logits = oracle.head(oracle(**enc).hidden_states[-1][0, read])
    expected = output_token_loss(logits, target, "ce")
    (0.1 * expected).backward()

    assert stats["retain_loss"] == pytest.approx(float(expected.detach()), rel=1e-6, abs=1e-7)
    torch.testing.assert_close(model.adapter.grad, oracle.adapter.grad, rtol=1e-5, atol=1e-7)
    assert model.head.weight.grad is None and model.embedding.weight.grad is None
    assert stats["retain_supervised_tokens"] == 2 * len(positions)
