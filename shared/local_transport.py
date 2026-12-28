"""Transport for local vLLM servers; separate from hosted API judges."""

import os


def _require_local_endpoint(url: str) -> None:
    """Local benchmark servers are distinct from hosted provider API models."""
    import ipaddress
    from urllib.parse import urlsplit

    host = urlsplit(url).hostname or ""
    if host in ("localhost", "127.0.0.1", "::1"):
        return
    try:
        addr = ipaddress.ip_address(host)
        if addr.is_private or addr.is_loopback:
            return
    except ValueError:
        pass
    raise ValueError(
        "Local benchmark transport requires a local/private vLLM endpoint; hosted models use load_agent"
    )


class LocalVLLMClient:
    """OpenAI-compatible local scoring requests, using explicit benchmark decoding."""

    def __init__(self, base_url: str):
        _require_local_endpoint(base_url)
        import openai

        self.client = openai.AsyncOpenAI(
            base_url=base_url,
            api_key=os.environ.get("VLLM_API_KEY", "EMPTY"),
            timeout=600,
            max_retries=0,
        )

    async def chat_completion(self, **kwargs):
        return await self.client.chat.completions.create(**kwargs)

    async def close(self):
        await self.client.close()


async def local_post_json(session, url: str, payload: dict, timeout: float):
    _require_local_endpoint(url)
    import aiohttp

    async with session.post(
        url, json=payload, timeout=aiohttp.ClientTimeout(total=timeout)
    ) as response:
        response.raise_for_status()
        return await response.json()


async def local_post_json_retry(
    session,
    url,
    payload,
    timeout,
    *,
    attempts=5,
    on_retry=None,
    health_check=None,
    backoff=0.25
):
    """Retry a local inference transport failure with the SAME prompt and seed.

    Transient HTTP errors are retried; request/schema errors are not. A failed health check aborts rather than
    disguising a dead GPU worker as a recoverable connection problem.
    """
    import asyncio
    import aiohttp

    if attempts < 1:
        raise ValueError("attempts must be positive")
    _require_local_endpoint(url)
    for attempt in range(attempts):
        try:
            return await local_post_json(session, url, payload, timeout)
        except (
            aiohttp.ClientConnectionError,
            aiohttp.ClientPayloadError,
            asyncio.TimeoutError,
            aiohttp.ClientResponseError,
        ) as exc:
            if isinstance(exc, aiohttp.ClientResponseError) and exc.status not in (
                408,
                429,
                500,
                502,
                503,
                504,
            ):
                raise
            if attempt + 1 == attempts:
                raise
            if health_check is not None and not await health_check():
                raise
            event = {
                "attempt_failed": attempt + 1,
                "error_type": type(exc).__name__,
                "status_code": getattr(exc, "status", None),
                "retry_after_seconds": min(4.0, backoff * 2**attempt),
            }
            if on_retry:
                on_retry(event)
            await asyncio.sleep(event["retry_after_seconds"])


def local_post_json_sync(url: str, payload: dict, timeout: float):
    _require_local_endpoint(url)
    import requests

    response = requests.post(url, json=payload, timeout=timeout)
    response.raise_for_status()
    return response.json()
