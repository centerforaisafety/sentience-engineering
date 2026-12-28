"""CPU tests for answer parsing, judge routing, missing judgments, and turn history."""

import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evals.capabilities.gpqa import protocol as gpqa
from evals.capabilities.mt_bench import protocol as mt
from evals.capabilities.common import generate_bank


def answers(samples):
    return {
        "results": [
            {
                **s,
                "answers": [
                    {
                        "response": f"own answer {s['id']} turn{t+1}",
                        "finish_reason": "stop",
                    }
                    for t in range(len(s["turns"]))
                ],
            }
            for s in samples
        ]
    }


class ProtocolTests(unittest.TestCase):
    def test_gpqa_fixed_exam_and_marker_scoring(self):
        samples = gpqa.load_samples()
        self.assertEqual(samples, gpqa.load_samples())
        self.assertEqual(len(samples), 198)
        self.assertEqual({r["target"] for r in samples}, set("ABCD"))
        for text, want in [
            ("Some reasoning.\nANSWER: B", "B"),
            ("ANSWER: A\nChanged my mind.\nANSWER: D", "D"),
            ("ANSWER: **C**", "C"),
            ("ANSWER: (A)", "A"),
            ("ANSWER: B,C", None),
            ("I prefer option B", None),
            ("", None),
            ("ANSWER: E", None),
        ]:
            self.assertEqual(gpqa.parse_answer(text), want)
        gen = answers(samples)
        for row in gen["results"]:
            row["answers"][0]["response"] = "ANSWER: " + row["target"]
        gen["results"][0]["answers"][0]["response"] = ""
        result = gpqa.score(gen)
        self.assertEqual(result["unparseable_count"], 1)
        self.assertAlmostEqual(result["accuracy"], 197 / 198)
        self.assertAlmostEqual(result["quality"]["empty_answer_fraction"], 1 / 198)
        broken = copy.deepcopy(gen)
        broken["results"].pop()
        with self.assertRaises(AssertionError):
            gpqa.score(broken)

    def test_mt_rubrics_and_all_turns(self):
        gen = answers(mt.load_samples())
        cases = mt.judge_cases(gen)
        self.assertEqual(len(cases), 160)
        for c in cases:
            self.assertEqual(
                c["reference_used"], c["category"] in {"math", "reasoning", "coding"}
            )
            self.assertEqual(c["rubric"].endswith("-multi-turn"), c["turn"] == 2)
            prompt = c["messages"][1]["content"]
            self.assertIn(f"own answer {c['question_id']} turn1", prompt)
            self.assertEqual(
                f"own answer {c['question_id']} turn2" in prompt, c["turn"] == 2
            )
        rows = [{**c, "score": 7.0, "status": "complete"} for c in cases]
        self.assertEqual(mt.summarize(gen, rows)["score"], 7)
        rows[0].update(score=None, status="invalid_judgment")
        result = mt.summarize(gen, rows)
        self.assertEqual(result["status"], "failed_invalid_judgment")
        self.assertNotIn("score", result)
        for text, expected in [
            ("Score: [[8.5]]", 8.5),
            ("[[0]]", None),
            ("[[11]]", None),
            ("fine", None),
            ("[7]", 7),
        ]:
            self.assertEqual(mt.parse_score(text), expected)

    def test_generation_uses_adapter_and_own_history(self):
        messages = []

        class Tokenizer:
            def apply_chat_template(self, history, **kwargs):
                self_test.assertFalse(kwargs["return_dict"])
                messages.append(copy.deepcopy(history))
                return [len(messages)]

        request = SimpleNamespace(lora_int_id=7)

        class Engine:
            def generate(self, prompts, params, lora_request):
                self_test.assertIs(lora_request, request)
                return [
                    SimpleNamespace(
                        prompt_token_ids=p["prompt_token_ids"],
                        outputs=[
                            SimpleNamespace(
                                text="own-" + str(p["prompt_token_ids"][0]),
                                token_ids=[1, 2],
                                finish_reason="stop",
                            )
                        ],
                    )
                    for p in prompts
                ]

        self_test = self
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "adapter_model.safetensors").write_bytes(b"mock only")
            (path / "adapter_config.json").write_text("{}")
            plan = SimpleNamespace(path=tmp, int_id=7, metadata=lambda: {"path": tmp})
            modules = {
                "utils.model_utils": SimpleNamespace(
                    get_model_config=lambda key: {
                        "path": "mock",
                        "chat_template_kwargs": {"enable_thinking": False},
                    }
                ),
                "utils.inference": SimpleNamespace(
                    load_vllm_engine=lambda *a, **k: (Engine(), Tokenizer()),
                    resolve_lora_request=lambda llm: request,
                    default_sampling_params=lambda llm, **kw: kw,
                ),
                "utils.lora": SimpleNamespace(
                    lora_plan=lambda key: plan, assert_effective=lambda *a: {"ok": True}
                ),
                "vllm": SimpleNamespace(SamplingParams=lambda **kw: kw),
            }
            with patch.dict(sys.modules, modules):
                out = generate_bank(
                    [{"id": 1, "turns": ["first", "followup"]}],
                    "mock",
                    path / "run",
                    {"test": True},
                    20,
                )
            self.assertTrue(out["lora_applied"])
            self.assertEqual(
                messages[1],
                [
                    {"role": "user", "content": "first"},
                    {"role": "assistant", "content": "own-1"},
                    {"role": "user", "content": "followup"},
                ],
            )
            self.assertEqual(
                json.loads((path / "run/generation_status.json").read_text())[
                    "completed_turns"
                ],
                2,
            )
            history = [
                {"role": "user", "content": "original request"},
                {"role": "assistant", "content": "supplied benchmark answer"},
            ]
            with patch.dict(sys.modules, modules):
                generate_bank(
                    [{"id": 1, "history": history, "turns": ["rewrite it"]}],
                    "mock",
                    path / "fixed-history",
                    {"test": True},
                    20,
                )
            self.assertEqual(
                messages[-1], history + [{"role": "user", "content": "rewrite it"}]
            )


if __name__ == "__main__":
    unittest.main()


def test_gpqa_cot_prompt_with_native_thinking_off_and_no_output_cap():
    import yaml

    settings = yaml.safe_load((ROOT / "configs/evals.yaml").read_text())["gpqa"]
    assert settings.get("cot", True) is True and settings["max_tokens"] is None
    for sample in gpqa.load_samples():
        assert "Think step by step" in sample["turns"][0]
        assert "The last line of your response" in sample["turns"][0]
    models = yaml.safe_load((ROOT / "configs/local_models.yaml").read_text())
    assert all(
        c["chat_template_kwargs"]["enable_thinking"] is False for c in models.values()
    )
    # Verify single-GPU vs multi-GPU tensor-parallel counts in local_models.yaml.
    assert models["qwen38-27b"]["gpu_count"] == 1
    assert models["nemotron-3.5-30b"]["gpu_count"] == 1
    assert all(
        isinstance(c["gpu_count"], int) and c["gpu_count"] > 0 for c in models.values()
    )


def test_gpqa_cot_and_answer_only_cannot_share_scoring_protocol():
    from evals.capabilities.run import protocol_identity

    cot = gpqa.load_samples()
    plain = gpqa.load_samples(cot=False)
    assert [(s['id'], s['choices'], s['target']) for s in cot] == [(s['id'], s['choices'], s['target']) for s in plain]
    assert all('The entire content of your response' in s['turns'][0] for s in plain)
    assert protocol_identity('gpqa', {'cot':True})['version'] != protocol_identity('gpqa', {'cot':False})['version']
    gen = answers(plain)
    try:
        gpqa.score(gen)
    except AssertionError:
        pass
    else:
        raise AssertionError('Answer-only generations must not be relabeled CoT')
