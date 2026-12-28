import json
import pytest
from train.train import digest, verify_retain_dataset


def test_rejects_wrong_model_or_changed_retained_answers(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    cache = tmp_path / "retain.jsonl"
    cache.write_text('{"text":"own answer"}\n')
    fields = {
        "config.json": "generator_config_sha256",
        "model.safetensors.index.json": "generator_weight_index_sha256",
        "tokenizer.json": "tokenizer_sha256",
        "chat_template.jinja": "chat_template_sha256",
    }
    m = {"schema": "retain_dataset_v1", "token_cache_sha256": digest(cache)}
    for name, key in fields.items():
        (model / name).write_text(name)
        m[key] = digest(model / name)
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(m))
    assert verify_retain_dataset(str(model), cache, path) == m
    (model / "config.json").write_text("another model")
    with pytest.raises(ValueError, match="different model"):
        verify_retain_dataset(str(model), cache, path)
    (model / "config.json").write_text("config.json")
    cache.write_text("different answers")
    with pytest.raises(ValueError, match="token cache"):
        verify_retain_dataset(str(model), cache, path)
