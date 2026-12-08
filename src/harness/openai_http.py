"""Sync OpenAI-compatible Chat Completions client (no asyncio)."""

from __future__ import annotations

import json
import time
from typing import Any

import httpx

from harness.llm import ChatMessage, Completion

_CLIENT: httpx.Client | None = None


def _client(timeout: float) -> httpx.Client:
    global _CLIENT
    if _CLIENT is None or _CLIENT.is_closed:
        _CLIENT = httpx.Client(
            timeout=timeout,
            limits=httpx.Limits(max_connections=8, max_keepalive_connections=4),
        )
    return _CLIENT


def chat_complete(
    *,
    model: str,
    messages: list[ChatMessage],
    api_key: str,
    base_url: str = "https://ai-gateway.vercel.sh/v1",
    timeout: float = 120.0,
    temperature: float = 0.2,
    retries: int = 5,
) -> Completion:
    url = base_url.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": m.role, "content": m.content} for m in messages],
        "temperature": temperature,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    last_exc: BaseException | None = None
    for attempt in range(retries):
        try:
            res = _client(timeout).post(url, headers=headers, json=payload)
            res.raise_for_status()
            data = res.json()
            break
        except (httpx.ConnectError, httpx.TransportError, httpx.HTTPStatusError) as exc:
            last_exc = exc
            # Retry transient Windows ephemeral-port exhaustion / 429 / 5xx.
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if status is not None and status < 500 and status != 429:
                raise
            time.sleep(0.5 * (2**attempt))
    else:
        assert last_exc is not None
        raise last_exc

    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"no choices in response: {json.dumps(data)[:500]}")
    content = choices[0].get("message", {}).get("content") or ""
    usage = data.get("usage") or {}
    prompt = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
    completion = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
    total = int(usage.get("total_tokens") or (prompt + completion))
    cost = float(usage.get("cost") or 0.0)
    return Completion(content=content, tokens=total, cost_usd=cost, raw=data)
