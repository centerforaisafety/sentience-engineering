import random
from train.train import OutputRetainer
from generating.retain.plan import SEED_XOR


def test_sparse_generation_preserves_original_sampler_sequence():
    rng = random.Random(0 ^ SEED_XOR)
    indices = [rng.randrange(21042) for _ in range(1600)]
    rows = [
        {"id": i, "sampling_pool_index": i, "sampling_pool_size": 21042, "input_ids": [1, 2], "assistant_target_positions": [1]}
        for i in sorted(set(indices))
    ]
    retainer = OutputRetainer(None, weight=0.1, max_length=1024, seed=0, rows=rows)
    actual = []
    for _ in range(200):
        actual.extend(r["id"] for r in retainer.sample_rows(8))
    assert actual == indices
