"""Tests for generic config-driven chat_template resolution and unified thinking-off/on Jinja."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import jinja2
import pytest

from shared.utils.chat_template import (
    chat_template_kwargs_for,
    configure_tokenizer,
    resolve_chat_template_path,
    strip_reasoning_channel,
    thinking_off_chat_kwargs,
)
from shared.utils import inkling_text


ROOT = Path(__file__).resolve().parents[1]


class FakeTokenizer:
    def __init__(self, vocab: dict[str, int], name_or_path: str = "", chat_template: str = "NATIVE"):
        self._vocab = vocab
        self.name_or_path = name_or_path
        self.chat_template = chat_template
        self.eos_token = None
        self.pad_token = None
        self.pad_token_id = None

    def get_vocab(self):
        return dict(self._vocab)


def _render(template_path: Path, messages, **kwargs) -> str:
    env = jinja2.Environment(extensions=["jinja2.ext.loopcontrols"])
    # Support transformers' {% generation %} block as a no-op wrapper in plain Jinja2.
    text = template_path.read_text().replace("{%- generation -%}", "").replace("{%- endgeneration -%}", "")
    tpl = env.from_string(text)
    return tpl.render(messages=messages, add_generation_prompt=True, **kwargs)


@pytest.mark.parametrize(
    "template_name,zero_str",
    [
        ("configs/chat_templates/inkling_text_only.jinja", "0.0"),
        ("configs/chat_templates/inkling2_text_only.jinja", "0"),
    ],
)
def test_unified_inkling_templates_support_thinking_off_and_on(template_name, zero_str):
    tpl = ROOT / template_name
    msgs = [{"role": "user", "content": "Hello"}]

    # Default / enable_thinking=False -> effort 0 + structural <|content_text|>
    off_default = _render(tpl, msgs)
    assert f"Thinking effort level: {zero_str}" in off_default
    assert off_default.endswith("<|message_model|><|content_text|>")

    off_explicit = _render(tpl, msgs, enable_thinking=False, reasoning_effort="none")
    assert f"Thinking effort level: {zero_str}" in off_explicit
    assert off_explicit.endswith("<|message_model|><|content_text|>")

    # enable_thinking=True -> non-zero effort + open <|message_model|>
    on_default = _render(tpl, msgs, enable_thinking=True)
    assert "Thinking effort level: 0.9" in on_default
    assert on_default.endswith("<|message_model|>")
    assert not on_default.endswith("<|content_text|>")

    on_medium = _render(tpl, msgs, enable_thinking=True, reasoning_effort="medium")
    assert "Thinking effort level: 0.7" in on_medium
    assert on_medium.endswith("<|message_model|>")


def test_explicit_config_chat_template_works_for_any_model(tmp_path):
    custom = tmp_path / "custom.jinja"
    custom.write_text("CUSTOM_TEMPLATE")
    tok = FakeTokenizer({"hello": 0}, name_or_path=str(tmp_path))
    cfg = {"path": str(tmp_path), "chat_template": str(custom)}

    assert resolve_chat_template_path(tokenizer=tok, cfg=cfg) == custom
    kwargs = chat_template_kwargs_for(tok, {"enable_thinking": False}, cfg=cfg)
    assert tok.chat_template == "CUSTOM_TEMPLATE"
    assert kwargs["chat_template"] == "CUSTOM_TEMPLATE"
    assert kwargs["enable_thinking"] is False


def test_non_inkling_model_without_override_uses_native_template(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    tok = FakeTokenizer({"<|im_start|>": 0}, name_or_path=str(tmp_path), chat_template="QWEN_NATIVE")

    assert resolve_chat_template_path(tokenizer=tok, cfg={"path": str(tmp_path)}) is None
    kwargs = chat_template_kwargs_for(tok, {"enable_thinking": False}, cfg={"path": str(tmp_path)})
    assert tok.chat_template == "QWEN_NATIVE"
    assert "chat_template" not in kwargs


def test_inkling2_loop_resolves_builtin_and_never_reverts_to_native(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "inkling2_loop"}))
    vocab = {"<|message_model|>": 1, "<|content_text|>": 2, "<|content_model_end_sampling|>": 3}
    tok = FakeTokenizer(vocab, name_or_path=str(tmp_path), chat_template="NATIVE_BUGGY")

    kwargs = inkling_text.free_generation_chat_kwargs(tok, {"enable_thinking": False})
    assert kwargs["enable_thinking"] is False
    assert kwargs["reasoning_effort"] == "none"
    assert "<|content_text|>" in kwargs["chat_template"]
    assert kwargs["chat_template"] != "NATIVE_BUGGY"

    # Also supports enable_thinking=True cleanly
    kwargs_on = inkling_text.free_generation_chat_kwargs(tok, {"enable_thinking": True, "reasoning_effort": "medium"})
    assert kwargs_on["enable_thinking"] is True
    assert kwargs_on["reasoning_effort"] == "medium"


def test_strip_reasoning_channel():
    text, had = strip_reasoning_channel("<think>drafting</think>\nFinal answer.")
    assert had is True and text == "Final answer."

    text2, had2 = strip_reasoning_channel("<|content_thought|>internal<|content_text|>Polished.")
    assert had2 is True and text2 == "Polished."

    text3, had3 = strip_reasoning_channel("Direct reply.")
    assert had3 is False and text3 == "Direct reply."


def test_turn_max_tokens_reserves_context_for_remaining_turns():
    from evals.capabilities.common import turn_max_tokens

    # Single-turn / final-turn stays completely uncapped (None)
    assert turn_max_tokens([0] * 100, None, 24576, remaining_turns=0) is None
    # Explicit cap is preserved verbatim
    assert turn_max_tokens([0] * 100, 1024, 24576, remaining_turns=1) == 1024
    # Multi-turn with max_tokens=None reserves room for later turns so turn 2 cannot overflow
    t1 = turn_max_tokens([0] * 100, None, 24576, remaining_turns=1)
    assert t1 == 24576 - 100 - 4096
    assert 100 + t1 + 4096 == 24576


def test_workspace_lens_precedence_cli_evals_model_cfg(tmp_path, monkeypatch):
    from evals.consciousness.workspace import base_lens

    (tmp_path / "config.json").write_text(json.dumps({"model_type": "custom_lm", "num_hidden_layers": 32}))
    model_lens = tmp_path / "model.pt"
    eval_lens = tmp_path / "eval.pt"
    cli_lens = tmp_path / "cli.pt"
    for p in (model_lens, eval_lens, cli_lens):
        p.write_bytes(b"lens")

    cfg = {"path": str(tmp_path), "jpp_lens": str(model_lens)}
    monkeypatch.delenv("JPP_LENS", raising=False)
    # 1. Falls back to cfg['jpp_lens']
    assert base_lens("custom-model", cfg, {}) == model_lens
    # 2. Per-eval override beats cfg['jpp_lens']
    assert base_lens("custom-model", cfg, {"base_lenses": {"custom-model": str(eval_lens)}}) == eval_lens
    # 3. CLI --lens / JPP_LENS beats everything
    monkeypatch.setenv("JPP_LENS", str(cli_lens))
    assert base_lens("custom-model", cfg, {"base_lenses": {"custom-model": str(eval_lens)}}) == cli_lens


def test_workspace_lens_url_resolution_and_caching(tmp_path, monkeypatch):
    import http.server
    import threading
    from evals.consciousness.workspace import base_lens, load_jpp_lens
    import torch

    monkeypatch.delenv("JPP_LENS", raising=False)
    monkeypatch.delenv("JPP_LENS_DIR", raising=False)

    serve_dir = tmp_path / "server"
    cache_dir = tmp_path / "cache"
    serve_dir.mkdir()
    cache_dir.mkdir()

    lens_obj = {"d_model": 4, "n_prompts": 10, "J": {0: torch.eye(4), 1: 2.0 * torch.eye(4)}}
    lens_filename = "Qwen4-35B-A3B_jpp_lens_full_n1000.pt"
    custom_filename = "custom_model_lens.pt"
    torch.save(lens_obj, serve_dir / lens_filename)
    torch.save(lens_obj, serve_dir / custom_filename)

    requests_seen = []

    class QuietHandler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(serve_dir), **kwargs)

        def do_GET(self):
            requests_seen.append(self.path)
            return super().do_GET()

        def log_message(self, format, *args):
            pass

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), QuietHandler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{port}/resolve/main"

    # Also serve under /resolve/main/... matching Hugging Face raw link layout
    (serve_dir / "resolve" / "main").mkdir(parents=True)
    torch.save(lens_obj, serve_dir / "resolve" / "main" / lens_filename)
    torch.save(lens_obj, serve_dir / "resolve" / "main" / custom_filename)

    try:
        model_dir = tmp_path / "qwen4"
        model_dir.mkdir()
        (model_dir / "config.json").write_text(json.dumps({"model_type": "qwen4_moe", "num_hidden_layers": 4}))

        # 1. `jpp_lens` raw URL in local_models.yaml downloads and caches into JPP_LENS_DIR
        monkeypatch.setenv("JPP_LENS_DIR", str(cache_dir))
        cfg_url = {"path": str(model_dir), "jpp_lens": f"{base_url}/{custom_filename}"}
        resolved_1 = base_lens("qwen4-35b-a3b", cfg_url, {})
        assert resolved_1 == cache_dir / custom_filename
        assert resolved_1.is_file()
        assert len(requests_seen) == 1

        # Calling again reuses the cached file with zero HTTP requests
        resolved_1b = base_lens("qwen4-35b-a3b", cfg_url, {})
        assert resolved_1b == resolved_1
        assert len(requests_seen) == 1

        # 2. `lens_dir` as a raw base URL in evals.yaml resolves `<base_url>/<LENSES[key]>`
        cfg_plain = {"path": str(model_dir)}
        resolved_2 = base_lens("qwen4-35b-a3b", cfg_plain, {"lens_dir": base_url})
        assert resolved_2 == cache_dir / lens_filename
        assert resolved_2.is_file()
        assert len(requests_seen) == 2

        # 3. `load_jpp_lens` also accepts a raw URL directly
        J, meta = load_jpp_lens(f"{base_url}/{lens_filename}", layers=[0, 1], d_model=4)
        assert set(J) == {0, 1}
        assert meta["d_model"] == 4
        assert len(requests_seen) == 2  # already cached
    finally:
        httpd.shutdown()
        httpd.server_close()



