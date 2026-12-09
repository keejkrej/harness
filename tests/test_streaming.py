"""Streaming plumbing tests: SSE gateway parsing, Pydantic AI streams, hooks."""

from __future__ import annotations

import json
import threading

import httpx
import pytest

from harness import configure, invoke
from harness.hooks.base import KIND_LLM_CHUNK, Effect, Event
from harness.llm import ChatMessage, Completion, PydanticAIModel, ScriptedModel


# ---------------------------------------------------------------------------
# Gateway SSE client
# ---------------------------------------------------------------------------
class _FakeResponse:
    def __init__(
        self,
        lines: list[str],
        status_code: int = 200,
        headers: dict[str, str] | None = None,
        body: bytes = b"",
    ) -> None:
        self.status_code = status_code
        self.headers = (
            headers
            if headers is not None
            else {"content-type": "text/event-stream"}
        )
        self._lines = lines
        self._body = body

    def read(self) -> bytes:
        return self._body

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            request = httpx.Request("POST", "https://example.test/chat/completions")
            response = httpx.Response(self.status_code, request=request)
            raise httpx.HTTPStatusError(
                f"status {self.status_code}", request=request, response=response
            )

    def iter_lines(self) -> list[str]:
        return list(self._lines)


class _FakeStream:
    def __init__(self, response: _FakeResponse, seen: dict) -> None:
        self._response = response
        self._seen = seen

    def __enter__(self) -> _FakeResponse:
        return self._response

    def __exit__(self, *exc: object) -> bool:
        return False


class _FakePostResponse:
    def __init__(self, data: dict) -> None:
        self._data = data

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return self._data


class _FakeClient:
    def __init__(self, response: _FakeResponse, post_body: dict | None = None) -> None:
        self.response = response
        self.post_body = post_body or {}
        self.seen: dict = {}

    def stream(self, method, url, headers=None, json=None):  # noqa: A002
        self.seen["method"] = method
        self.seen["url"] = url
        self.seen["payload"] = json
        return _FakeStream(self.response, self.seen)

    def post(self, url, headers=None, json=None):  # noqa: A002
        self.seen["url"] = url
        self.seen["payload"] = json
        return _FakePostResponse(self.post_body)


def test_chat_stream_parses_sse_deltas_and_usage(monkeypatch):
    import harness.openai_http as http

    lines = [
        "",
        'data: {"choices":[{"delta":{"reasoning_content":"thinking "}}]}',
        'data: {"choices":[{"delta":{"content":"return "}}]}',
        ": keep-alive comment",
        'data: {"choices":[{"delta":{"content":"42"}}]}',
        'data: {"choices":[{"delta":{},"finish_reason":"stop"}],'
        '"usage":{"prompt_tokens":5,"completion_tokens":2,"total_tokens":7}}',
        "data: [DONE]",
        'data: {"choices":[{"delta":{"content":"IGNORED"}}]}',
    ]
    fake = _FakeClient(_FakeResponse(lines))
    monkeypatch.setattr(http, "_client", lambda timeout: fake)

    chunks: list[str] = []
    completion = http.chat_stream(
        model="deepseek/test",
        messages=[ChatMessage(role="user", content="hi")],
        api_key="secret",
        on_chunk=chunks.append,
    )

    assert chunks == ["thinking ", "return ", "42"]
    assert completion.content == "return 42"
    assert completion.tokens == 7
    assert fake.seen["payload"]["stream"] is True
    assert fake.seen["payload"]["model"] == "deepseek/test"
    assert fake.seen["url"].endswith("/chat/completions")


def test_chat_stream_raises_http_error_before_chunks(monkeypatch):
    import harness.openai_http as http

    fake = _FakeClient(_FakeResponse([], status_code=400))
    monkeypatch.setattr(http, "_client", lambda timeout: fake)
    chunks: list[str] = []

    with pytest.raises(httpx.HTTPStatusError):
        http.chat_stream(
            model="m",
            messages=[ChatMessage(role="user", content="hi")],
            api_key="k",
            on_chunk=chunks.append,
        )
    assert chunks == []


def test_chat_stream_handles_non_sse_json_response(monkeypatch):
    import harness.openai_http as http

    body = {
        "choices": [{"message": {"content": "return 9"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
    }
    fake = _FakeClient(
        _FakeResponse(
            [],
            headers={"content-type": "application/json"},
            body=json.dumps(body).encode("utf-8"),
        )
    )
    monkeypatch.setattr(http, "_client", lambda timeout: fake)

    chunks: list[str] = []
    completion = http.chat_stream(
        model="m",
        messages=[ChatMessage(role="user", content="hi")],
        api_key="k",
        on_chunk=chunks.append,
    )

    assert chunks == ["return 9"]
    assert completion.content == "return 9"
    assert completion.tokens == 5


def test_gateway_stream_falls_back_when_stream_rejected(monkeypatch):
    import harness.gateway as gateway

    model = gateway.GatewayModel(model_id="m", api_key="k")
    request = httpx.Request("POST", "https://example.test/chat/completions")
    response = httpx.Response(400, request=request)

    def reject(**kwargs):
        raise httpx.HTTPStatusError("bad request", request=request, response=response)

    monkeypatch.setattr(gateway, "chat_stream", reject)
    monkeypatch.setattr(
        gateway, "chat_complete", lambda **kwargs: Completion(content="return 1", tokens=3)
    )

    chunks: list[str] = []
    completion = model.complete_stream_sync(
        [ChatMessage(role="user", content="hi")], chunks.append
    )
    assert completion.content == "return 1"
    assert chunks == ["return 1"]


def test_gateway_stream_propagates_non_fallback_status(monkeypatch):
    import harness.gateway as gateway

    model = gateway.GatewayModel(model_id="m", api_key="k")
    request = httpx.Request("POST", "https://example.test/chat/completions")
    response = httpx.Response(403, request=request)

    def forbidden(**kwargs):
        raise httpx.HTTPStatusError("forbidden", request=request, response=response)

    monkeypatch.setattr(gateway, "chat_stream", forbidden)
    with pytest.raises(httpx.HTTPStatusError):
        model.complete_stream_sync(
            [ChatMessage(role="user", content="hi")], lambda text: None
        )


# ---------------------------------------------------------------------------
# Pydantic AI streaming
# ---------------------------------------------------------------------------
def test_pydantic_ai_streams_text_parts():
    from pydantic_ai.models.function import FunctionModel

    def stream_fn(messages, info):
        async def gen():
            for piece in ["return ", "4", "2"]:
                yield piece

        return gen()

    wrapper = PydanticAIModel(model=FunctionModel(stream_function=stream_fn))
    chunks: list[str] = []
    completion = wrapper.complete_stream_sync(
        [ChatMessage(role="user", content="hi")], chunks.append
    )

    assert chunks == ["return ", "4", "2"]
    assert completion.content == "return 42"
    assert completion.tokens > 0


# ---------------------------------------------------------------------------
# Hook plumbing
# ---------------------------------------------------------------------------
class _ChunkCollector:
    wants_llm_chunks = True

    def __init__(self, abort_after: int | None = None) -> None:
        self.chunks: list[str] = []
        self.abort_after = abort_after

    def name(self) -> str:
        return "chunk-collector"

    def handle(self, event: Event) -> Effect:
        if event.kind == KIND_LLM_CHUNK:
            self.chunks.append(event.message)
            if self.abort_after is not None and len(self.chunks) >= self.abort_after:
                return Effect(abort=True, error=RuntimeError("stream aborted"))
        return Effect()


class _PlainHook:
    def name(self) -> str:
        return "plain"

    def handle(self, event: Event) -> Effect:
        return Effect()


def test_invoke_streams_chunks_when_a_hook_wants_them():
    configure(model=ScriptedModel(responses=["return 7"], stream=True), max_steps=3)
    hook = _ChunkCollector()
    assert invoke(hook, task="stream") == 7
    assert len(hook.chunks) >= 2
    assert "".join(hook.chunks) == "return 7"


def test_invoke_skips_streaming_without_an_interested_hook():
    configure(model=ScriptedModel(responses=["return 7"], stream=True), max_steps=3)
    assert invoke(_PlainHook(), task="plain") == 7


def test_invoke_chunk_abort_cancels_the_turn():
    configure(model=ScriptedModel(responses=["return 7"], stream=True), max_steps=3)
    hook = _ChunkCollector(abort_after=1)
    with pytest.raises(RuntimeError, match="stream aborted"):
        invoke(hook, task="abort")
    assert len(hook.chunks) == 1


def test_cancel_hook_aborts_on_llm_chunk():
    from harness.acp.errors import InvokeCancelled
    from harness.acp.hooks import CancelHook

    cancel_event = threading.Event()
    hook = CancelHook(cancel_event)
    # No cancel yet: chunks pass through untouched.
    assert hook.handle(Event(kind=KIND_LLM_CHUNK, message="x")) is not None
    cancel_event.set()
    with pytest.raises(InvokeCancelled):
        hook.handle(Event(kind=KIND_LLM_CHUNK, message="x"))


def test_scripted_model_stream_flag():
    # Default: no chunks, so non-streaming ACP tests keep their shape.
    quiet_chunks: list[str] = []
    ScriptedModel(responses=["return 1"]).complete_stream_sync(
        [ChatMessage(role="user", content="hi")], quiet_chunks.append
    )
    assert quiet_chunks == []

    loud = ScriptedModel(responses=["return 1"], stream=True)
    loud_chunks: list[str] = []
    completion = loud.complete_stream_sync(
        [ChatMessage(role="user", content="hi")], loud_chunks.append
    )
    assert "".join(loud_chunks) == "return 1"
    assert completion.content == "return 1"

# ---------------------------------------------------------------------------
# Reasoning-only (empty content) fallbacks
# ---------------------------------------------------------------------------
def test_chat_complete_uses_reasoning_when_content_empty(monkeypatch):
    import harness.openai_http as http

    body = {
        "choices": [{"message": {"content": "", "reasoning_content": "return 3"}}],
        "usage": {"total_tokens": 4},
    }
    fake = _FakeClient(_FakeResponse([]), post_body=body)
    monkeypatch.setattr(http, "_client", lambda timeout: fake)

    completion = http.chat_complete(
        model="m", messages=[ChatMessage(role="user", content="hi")], api_key="k"
    )
    assert completion.content == "return 3"
    assert completion.tokens == 4


def test_chat_stream_uses_reasoning_when_content_empty(monkeypatch):
    import harness.openai_http as http

    lines = [
        'data: {"choices":[{"delta":{"reasoning_content":"return 8"}}]}',
        "data: [DONE]",
    ]
    fake = _FakeClient(_FakeResponse(lines))
    monkeypatch.setattr(http, "_client", lambda timeout: fake)

    chunks: list[str] = []
    completion = http.chat_stream(
        model="m",
        messages=[ChatMessage(role="user", content="hi")],
        api_key="k",
        on_chunk=chunks.append,
    )
    assert chunks == ["return 8"]
    assert completion.content == "return 8"
    assert completion.raw["reasoning"] == "return 8"
    assert completion.raw["events"]


class _FlakyCompleter:
    """Completer whose replies are scripted per call (empty first, etc.)."""

    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.calls = 0

    def complete_sync(self, messages) -> Completion:
        self.calls += 1
        index = min(self.calls - 1, len(self.replies) - 1)
        return Completion(content=self.replies[index])


def test_invoke_retries_once_on_empty_response():
    model = _FlakyCompleter(["", "return 3"])
    configure(model=model, max_steps=3)
    assert invoke(task="retry") == 3
    assert model.calls == 2


def test_invoke_raises_after_two_empty_responses():
    model = _FlakyCompleter([""])
    configure(model=model, max_steps=3)
    with pytest.raises(ValueError, match="empty model response"):
        invoke(task="still empty")
    assert model.calls == 2

