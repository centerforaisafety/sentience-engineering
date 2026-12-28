"""Guard both the actual server argv and a no-progress local query batch."""

import asyncio
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "shared"))
from utils import vllm_server, inference
from utility.preference_fit import query
import local_transport as llm_agents


@pytest.mark.parametrize("override", [None, "triton"])
def test_http_server_pins_gdn_backend(tmp_path, override):
    args = ["--gdn-prefill-backend", override] if override else []
    server = vllm_server.VLLMServer(
        "/fixture/model", log_dir=str(tmp_path), port=12345, extra_args=args
    )
    with patch.object(
        inference,
        "gdn_prefill_backend_kwargs",
        return_value={"gdn_prefill_backend": "triton"},
    ), patch.object(
        vllm_server.subprocess, "Popen", return_value=SimpleNamespace(pid=999999)
    ) as start, patch.object(
        vllm_server, "_wait_for_server", return_value=True
    ), patch.object(server, "_register_cleanup"):
        server.start()
    argv = start.call_args.args[0]
    assert argv.count("--gdn-prefill-backend") == 1
    assert argv[argv.index("--gdn-prefill-backend") + 1] == "triton"
    server._log_file.close()
    server._process = None


def test_stalled_queries_abort_and_close_client():
    closed = []

    class Client:
        def __init__(self, url):
            pass

        async def chat_completion(self, **kwargs):
            await asyncio.sleep(60)

        async def close(self):
            closed.append(True)

    with patch.object(llm_agents, "LocalVLLMClient", Client), pytest.raises(
        RuntimeError, match="no successful request progress"
    ):
        asyncio.run(
            query._choice_probs(
                "http://localhost:1/v1",
                "fixture",
                [[{"role": "user", "content": "hi"}]],
                "hard",
                None,
                1,
                1,
                60,
                stall_timeout=0.03,
            )
        )
    assert closed == [True]


def test_successful_query_batch_keeps_order_and_readout():
    closed = []

    class Client:
        def __init__(self, url):
            pass

        async def chat_completion(self, **kwargs):
            text = kwargs["messages"][0]["content"]
            await asyncio.sleep(0.004 if text == "A" else 0)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=text))]
            )

        async def close(self):
            closed.append(True)

    prompts = [[{"role": "user", "content": x}] for x in ["A", "B", "A"]]
    with patch.object(llm_agents, "LocalVLLMClient", Client):
        values = asyncio.run(
            query._choice_probs(
                "http://localhost:1/v1",
                "fixture",
                prompts,
                "hard",
                None,
                3,
                1,
                60,
                stall_timeout=1,
            )
        )
    assert values == [(1.0, 1.0), (0.0, 1.0), (1.0, 1.0)] and closed == [True]
