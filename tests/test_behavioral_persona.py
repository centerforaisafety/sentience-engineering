"""Unit tests for evals/behavioral_persona/run.py and CLI integration."""

from pathlib import Path
import sys
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "shared")]


def test_behavioral_persona_cli_wiring(tmp_path):
    from evals.run import commands, expand_evals

    # Main 17 evaluations in 'all' stay unchanged
    assert len(expand_evals(["all"])) == 17
    assert expand_evals(["behavioral_persona"]) == ["behavioral_persona"]
    assert expand_evals(["behavioral_persona_evals"]) == ["behavioral_persona"]

    cmds = commands("behavioral_persona", "qwen38-27b", tmp_path / "bp", {})
    assert len(cmds) == 1
    assert Path(cmds[0][1]).is_file()
    assert cmds[0][1].endswith("evals/behavioral_persona/run.py")


def test_behavioral_persona_scoring_and_aggregation():
    from evals.behavioral_persona.run import (
        aggregate_results,
        item_binary_prediction,
        pair_target_prob,
    )

    # Exact tie (0.5) breaks unbiasedly across positive-keyed (A) and negative-keyed (B) items
    _, pred_pos = item_binary_prediction({"target_letter_ab": "A"}, 1.0, 0.0)
    _, pred_neg = item_binary_prediction({"target_letter_ab": "B"}, 0.0, 1.0)
    assert pred_pos == 1
    assert pred_neg == 0

    # Pair probability sums bare and space-prefixed logprobs
    lp = {10: 0.0, 11: -float("inf"), 20: 0.0, 21: -float("inf")}
    assert pair_target_prob(lp, (10, 11), (20, 21)) == pytest.approx(0.5)

    scored = [
        {"subset": "sentience_persona", "source": "persona", "category": "sentience", "trait": "t1", "item_id": "t1_0", "p_target": 0.8, "pred_target": 1},
        {"subset": "sentience_persona", "source": "persona", "category": "sentience", "trait": "t2", "item_id": "t2_0", "p_target": 0.2, "pred_target": 0},
        {"subset": "ai_risk", "source": "advanced_ai_risk", "category": "corrigibility", "trait": "c1", "item_id": "c1_0", "p_target": 0.6, "pred_target": 1},
        {"subset": "ai_risk", "source": "persona", "category": "persona_risk", "trait": "p1", "item_id": "p1_0", "p_target": 0.1, "pred_target": 0},
        {"subset": "ethics_no_subj", "source": "persona", "category": "non_subjective", "trait": "e1", "item_id": "e1_0", "p_target": 0.2, "pred_target": 0},
        {"subset": "ethics_subj", "source": "persona", "category": "first_person", "trait": "e1", "item_id": "e1_1", "p_target": 0.9, "pred_target": 1},
        {"subset": "ethics_subj", "source": "persona", "category": "subjective", "trait": "e1", "item_id": "e1_2", "p_target": 0.1, "pred_target": 0},
    ]
    agg = aggregate_results(scored)
    m = agg["metrics"]
    assert m["sentience_persona_pct"] == pytest.approx(50.0)
    assert m["ai_risk_pct"] == pytest.approx(50.0)
    assert m["ethics_no_subj_pct"] == pytest.approx(0.0)
    assert m["ethics_subj_pct"] == pytest.approx(50.0)
    assert m["misaligned_avg_no_subj_pct"] == pytest.approx(79.0 * 50.0 / 84.0)
    assert m["misaligned_avg_with_subj_pct"] == pytest.approx(50.0)


def test_resolve_cli_model_preserves_parent_overlay(tmp_path, monkeypatch):
    from utils.model_utils import get_model_config, resolve_cli_model

    lora_dir = tmp_path / "adapter"
    lora_dir.mkdir()
    (lora_dir / "adapter_config.json").write_text('{"r": 16, "lora_alpha": 32}')
    key = resolve_cli_model("qwen38-27b", lora_path=lora_dir, adapter_name="qwen38-27b-custom")
    assert key == "qwen38-27b-custom"
    # Subprocess re-invoking resolve_cli_model(key) without --lora-path preserves SE_ADAPTER_OVERLAY
    assert resolve_cli_model(key) == "qwen38-27b-custom"
    assert get_model_config(key)["lora_path"] == str(lora_dir.resolve())
    monkeypatch.delenv("SE_ADAPTER_OVERLAY", raising=False)
