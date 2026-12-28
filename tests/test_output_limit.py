"""Null output limits must survive config/CLI plumbing as explicit None."""

from pathlib import Path
import pytest
import yaml
from evals.capabilities.common import check_prompt_fits, generation_context_size, optional_max_tokens
from evals.capabilities.gpqa import protocol as gpqa
from evals import run


@pytest.mark.parametrize("value", [None, "None", "none", "null", "auto"])
def test_null_stays_none(value):
    assert optional_max_tokens(value) is None
    assert generation_context_size(optional_max_tokens(value)) == 131072


def test_explicit_limits_still_validated():
    assert optional_max_tokens("32") == 32
    with pytest.raises(ValueError):
        optional_max_tokens("0")
    check_prompt_fits([1] * 100, None, 101)
    with pytest.raises(AssertionError):
        check_prompt_fits([1] * 101, None, 101)
    with pytest.raises(AssertionError):
        check_prompt_fits([1] * 100, 2, 101)


def test_defaults_and_cli_do_not_reinstate_numeric_limit():
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "configs/evals.yaml").read_text())
    for kind in ["gpqa", "mt_bench", "ifbench"]:
        assert config[kind]["max_tokens"] is None
    for name, section in config.items():
        if isinstance(section, dict) and "max_tokens" in section:
            assert section["max_tokens"] is None, f"Numeric max_tokens found in {name}"
    mmlu_cmd = run.commands("mmlu", "fixture", Path("/tmp/fixture"), config)[0]
    assert "--max_tokens" not in mmlu_cmd
    assert gpqa.protocol_version(True, None) != gpqa.protocol_version(True, 12288)
