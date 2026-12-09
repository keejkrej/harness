"""Sync OpenAI-compatible Chat Completions client (no asyncio)."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from typing import Any

import httpx

from harness.llm import ChatMessage, Completion

_CLIENT: httpx.Client | None = None
MAX_RAW_EVENTS = 400


def _client(timeout: float) -> httpx.Client:
    global _CLIENT
    if _CLIENT is None or _CLIENT.is_closed:
        _CLIENT = httpx.Client(
            timeout=timeout,
            limits=httpx.Limits(max_connections=8, max_keepalive_connections=4),
        )
    return _CLIENT


def _message_payload(message: ChatMessage) -> dict[str, Any]:
    """Chat-completions message body; images become ``image_url`` parts."""
    if not message.images:
        return {"role": message.role, "content": message.content}
    parts: list[dict[str, Any]] = []
    if message.content:
        parts.append({"type": "text", "text": message.content})
    for image in message.images:
        parts.append({"type": "image_url", "image_url": {"url": image.data_url}})
    return {"role": message.role, "content": parts}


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
        "messages": [_message_payload(m) for m in messages],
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
    message = choices[0].get("message", {}) or {}
    content = message.get("content") or ""
    if not str(content).strip():
        # Reasoning-only replies (DeepSeek-style): fall back to the reasoning
        # text instead of handing an empty response to the agent loop.
        reason = message.get("reasoning_content") or message.get("reasoning")
        if isinstance(reason, str) and reason.strip():
            content = reason
    usage = data.get("usage") or {}
    prompt = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
    completion = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
    total = int(usage.get("total_tokens") or (prompt + completion))
    cost = float(usage.get("cost") or 0.0)
    return Completion(content=content, tokens=total, cost_usd=cost, raw=data)


def _usage_numbers(usage: Any) -> tuple[int, float]:
    if not isinstance(usage, dict):
        return 0, 0.0
    prompt = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
    completion = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
    total = int(usage.get("total_tokens") or (prompt + completion))
    cost = float(usage.get("cost") or 0.0)
    return total, cost


def _completion_from_json(
    data: Any, emit: Callable[[str], None]
) -> Completion:
    """Build a completion from a non-streamed chat-completions body."""
    if not isinstance(data, dict):
        data = {}
    choices = data.get("choices") or []
    message = (choices[0].get("message") if choices else {}) or {}
    content = message.get("content") or ""
    reasoning = message.get("reasoning_content") or message.get("reasoning")
    if isinstance(reasoning, str) and reasoning:
        emit(reasoning)
    if isinstance(content, str) and content:
        emit(content)
    elif isinstance(reasoning, str) and reasoning.strip():
        # Reasoning-only body: use it as the content so the loop has something.
        content = reasoning
    total, cost = _usage_numbers(data.get("usage"))
    return Completion(
        content=content if isinstance(content, str) else "",
        tokens=total,
        cost_usd=cost,
        raw=data,
    )


def chat_stream(
    *,
    model: str,
    messages: list[ChatMessage],
    api_key: str,
    on_chunk: Callable[[str], None],
    base_url: str = "https://ai-gateway.vercel.sh/v1",
    timeout: float = 300.0,
    temperature: float = 0.2,
    retries: int = 5,
) -> Completion:
    """Stream ``POST /chat/completions`` (``stream: true``, SSE) via httpx.

    ``on_chunk`` receives content and reasoning deltas as they arrive. Retries
    only happen before the first chunk; once output started, errors surface so
    the caller never has to worry about duplicated text.
    """
    url = base_url.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": [_message_payload(m) for m in messages],
        "temperature": temperature,
        "stream": True,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
    }

    emitted = False

    def emit(text: str) -> None:
        nonlocal emitted
        if text:
            emitted = True
            on_chunk(text)

    last_exc: BaseException | None = None
    for attempt in range(retries):
        parts: list[str] = []
        reasoning_parts: list[str] = []
        usage: dict[str, Any] = {}
        events: list[dict[str, Any]] = []
        try:
            with _client(timeout).stream(
                "POST", url, headers=headers, json=payload
            ) as response:
                if response.status_code >= 400:
                    # Read first so raise_for_status can include the body.
                    response.read()
                    response.raise_for_status()
                content_type = str(response.headers.get("content-type", "")).lower()
                if "text/event-stream" not in content_type:
                    # Provider ignored ``stream: true`` and returned a normal
                    # JSON completion; surface it as one chunk.
                    body = response.read()
                    try:
                        parsed = json.loads(body or b"{}")
                    except (json.JSONDecodeError, TypeError):
                        parsed = {}
                    return _completion_from_json(parsed, emit)
                for raw_line in response.iter_lines():
                    line = raw_line.strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data = line[len("data:") :].strip()
                    if data == "[DONE]":
                        break
                    try:
                        event = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    events.append(event)
                    if isinstance(event.get("usage"), dict):
                        usage = event["usage"]
                    choices = event.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    reasoning = delta.get("reasoning_content") or delta.get(
                        "reasoning"
                    )
                    if isinstance(reasoning, str) and reasoning:
                        reasoning_parts.append(reasoning)
                        emit(reasoning)
                    piece = delta.get("content")
                    if isinstance(piece, str) and piece:
                        parts.append(piece)
                        emit(piece)
        except httpx.HTTPStatusError as exc:
            status = getattr(exc.response, "status_code", 0)
            if (status >= 500 or status == 429) and not emitted and attempt < retries - 1:
                last_exc = exc
                time.sleep(0.5 * (2**attempt))
                continue
            raise
        except (httpx.ConnectError, httpx.TransportError) as exc:
            if emitted or attempt == retries - 1:
                raise
            last_exc = exc
            time.sleep(0.5 * (2**attempt))
            continue
        total, cost = _usage_numbers(usage)
        reasoning_text = "".join(reasoning_parts)
        content = "".join(parts)
        if not content.strip() and reasoning_text.strip():
            # Reasoning-only stream (no visible content delta): use it as the
            # completion so the agent loop does not see an empty response.
            content = reasoning_text
        return Completion(
            content=content,
            tokens=total,
            cost_usd=cost,
            raw={
                "usage": usage,
                "streamed": True,
                "reasoning": reasoning_text,
                # Recent SSE events (the trace writer caps the record size).
                "events": events[-MAX_RAW_EVENTS:],
            },
        )

    assert last_exc is not None
    raise last_exc
