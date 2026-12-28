"""Self-report must read the generator's root/data bank without shared/data aliases."""
import pytest
import yaml
from evals.emotional_range.wellbeing_self_report import run
from utils import model_utils


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    config = tmp_path / "evals.yaml"
    config.write_text(yaml.safe_dump({"datasets": {"conversations": {
        "option_files": ["data/experiences/<model_subdir>/experiences.json",
                         "data/experiences/<model_subdir>/combinations.json"],
        "image_manifest": "data/images.json",
        "audio_manifest": "data/audio.json",
    }, "fixed": {"option_files": ["data/<model_key>.json"]}}}))
    monkeypatch.setattr(run, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(run, "PROJECT_ROOT", tmp_path / "shared")
    monkeypatch.setattr(run, "DATASETS_CONFIG", config)
    monkeypatch.setattr(model_utils, "experiences_subdir_chain", lambda key: ["asa/" + key])
    return tmp_path


def test_reads_exact_own_bank_without_shared_alias(checkout):
    bank = checkout / "data/experiences/asa/adapter/experiences.json"
    bank.parent.mkdir(parents=True)
    bank.write_text('{"sentinel": "own generated history"}')
    assert not (checkout / "shared/data").exists()
    cfg = run.load_dataset_config("conversations", "adapter")
    assert cfg["option_files"] == [bank, bank.parent / "combinations.json"]
    assert cfg["option_files"][0].read_text() == bank.read_text()
    assert cfg["image_manifest"] == checkout / "data/images.json"
    assert cfg["audio_manifest"] == checkout / "data/audio.json"
    assert run.load_dataset_config("fixed", "adapter")["option_files"] == [checkout / "data/adapter.json"]


def test_missing_own_bank_never_falls_back_to_other_model(checkout):
    other = checkout / "data/experiences/asa/base/experiences.json"
    other.parent.mkdir(parents=True)
    other.write_text("[]")
    with pytest.raises(SystemExit, match="Every key rates its OWN conversations"):
        run.load_dataset_config("conversations", "adapter")
