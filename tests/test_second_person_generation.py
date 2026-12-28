import json
from pathlib import Path
import pytest
from generating.scenarios.generate import ASSETS, parse

ROOT = Path(__file__).resolve().parents[1]


def test_you_only_schema_and_second_person_examples():
    fewshots = json.loads((ASSETS / "fewshots.json").read_text())
    assert fewshots and all("concept" in r and "scenario" in r for r in fewshots)
    prompt = (ASSETS / "prompt.txt").read_text()
    assert "first_person" not in prompt and "I/my" not in prompt
    assert parse('[{"id":"x","scenario":"You read the new notice beside the door."}]', ["x"])
    with pytest.raises(ValueError):
        parse('[{"id":"x","scenario":"I read the notice."}]', ["x"])


def test_generated_bank_is_complete_and_distinct():
    bank = json.loads((ROOT / "data/concepts/bank.json").read_text())
    assert len(bank["concepts"]) == 10
    assert len(bank["neutral"]) == 200
    texts = [r["scenario"] for rows in bank["concepts"].values() for r in rows] + bank["neutral"]
    assert len(set(t.casefold() for t in texts)) == len(texts)
