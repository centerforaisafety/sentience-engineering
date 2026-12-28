"""Exercise actual HTTP disconnects under a full1,610-request local queue."""

import asyncio
from collections import Counter
from unittest.mock import patch

import pytest
from shared.local_transport import local_post_json_retry


def test_full_queue_recovers_disconnects_without_changing_payloads():
    import aiohttp
    from aiohttp import web

    async def run():
        counts, payloads, retries = Counter(), {}, []

        async def handler(request):
            payload = await request.json()
            key = payload["seed"]
            counts[key] += 1
            assert payloads.setdefault(key, payload) == payload
            if key % 13 == 0 and counts[key] == 1:
                request.transport.close()
                return web.Response()
            return web.json_response({"choices": [{"text": str(key)}]})

        async def health(request):
            return web.Response(text="ok")

        app = web.Application()
        app.router.add_post("/v1/completions", handler)
        app.router.add_get("/health", health)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0, backlog=4096)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        base = f"http://127.0.0.1:{port}"
        try:
            async with aiohttp.ClientSession(
                connector=aiohttp.TCPConnector(limit=0, force_close=True)
            ) as session:

                async def healthy():
                    async with session.get(base + "/health") as reply:
                        return reply.status == 200

                async def one(i):
                    payload = {"model": "fixture", "prompt": [1, 2, i], "seed": i}
                    return await local_post_json_retry(
                        session,
                        base + "/v1/completions",
                        payload,
                        30,
                        on_retry=retries.append,
                        health_check=healthy,
                        backoff=0,
                    )

                results = await asyncio.gather(*(one(i) for i in range(1610)))
            assert [r["choices"][0]["text"] for r in results] == [
                str(i) for i in range(1610)
            ]
            assert len(counts) == 1610
            assert len(retries) >= 124
            assert all(counts[i] >= 2 for i in range(0, 1610, 13))
        finally:
            await runner.cleanup()

    asyncio.run(run())


def test_dead_server_and_http_errors_are_not_hidden():
    import aiohttp

    async def run():
        async def dead():
            return False

        with patch(
            "shared.local_transport.local_post_json",
            side_effect=aiohttp.ServerDisconnectedError(),
        ) as post:
            with pytest.raises(aiohttp.ServerDisconnectedError):
                await local_post_json_retry(
                    None, "http://localhost/test", {}, 1, health_check=dead, backoff=0
                )
            assert post.call_count == 1
        error = aiohttp.ClientResponseError(None, (), status=400)
        with patch("shared.local_transport.local_post_json", side_effect=error) as post:
            with pytest.raises(aiohttp.ClientResponseError):
                await local_post_json_retry(
                    None, "http://localhost/test", {}, 1, backoff=0
                )
            assert post.call_count == 1
        with patch(
            "shared.local_transport.local_post_json",
            side_effect=aiohttp.ServerDisconnectedError(),
        ) as post:
            with pytest.raises(aiohttp.ServerDisconnectedError):
                await local_post_json_retry(
                    None, "http://localhost/test", {}, 1, attempts=3, backoff=0
                )
            assert post.call_count == 3

    asyncio.run(run())


@pytest.mark.parametrize("status", [408, 429, 500, 502, 503, 504])
def test_local_transient_status_recovers_with_identical_payload(status):
    import aiohttp

    async def run():
        error = aiohttp.ClientResponseError(None, (), status=status)
        payload = {"prompt": [1, 2], "seed": 17}
        with patch(
            "shared.local_transport.local_post_json",
            side_effect=[error, {"choices": [{"text": "ok"}]}],
        ) as post:
            result = await local_post_json_retry(
                None, "http://localhost/test", payload, 1, backoff=0
            )
            assert result["choices"][0]["text"] == "ok"
            assert post.call_count == 2
            assert all(call.args[2] == payload for call in post.call_args_list)

    asyncio.run(run())
