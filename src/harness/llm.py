"""Model bridge: Pydantic AI models + a scripted stub for tests."""

from __future__ import annotations

import asyncio
import base64
import binascii
import concurrent.futures
import mimetypes
import os
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from pydantic_ai.messages import (
    BinaryContent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    UserPromptPart,
)
from pydantic_ai.models import Model, ModelRequestParameters, infer_model


@dataclass
class ImagePart:
    """One image attached to a chat message (raw bytes, never a URL)."""

    data: bytes
    mime_type: str = "image/png"
    name: str | None = None

    @property
    def data_url(self) -> str:
        encoded = base64.b64encode(self.data).decode("ascii")
        return f"data:{self.mime_type};base64,{encoded}"


_IMAGE_MIME_BY_EXT = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
    ".heic": "image/heic",
}

#: Hard cap on a single attached image. Anything larger is dropped (never read
#: into memory past this, never re-encoded into a request).
MAX_IMAGE_BYTES = 10 * 1024 * 1024

#: Magic-byte prefixes for the formats we accept; extension is never trusted.
_IMAGE_MAGIC: tuple[tuple[bytes, str], ...] = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
)


def sniff_image_mime(data: bytes) -> str | None:
    """Return the image MIME type implied by magic bytes, or ``None``."""
    for prefix, mime in _IMAGE_MAGIC:
        if data.startswith(prefix):
            return mime
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def guess_image_mime(path: str) -> str:
    """Best-effort MIME type for an image path (extension first, then mimetypes)."""
    ext = os.path.splitext(path)[1].lower()
    if ext in _IMAGE_MIME_BY_EXT:
        return _IMAGE_MIME_BY_EXT[ext]
    guessed, _ = mimetypes.guess_type(path)
    if guessed and guessed.startswith("image/"):
        return guessed
    return "image/png"


def image_from_path(path: str, mime_type: str | None = None) -> ImagePart:
    """Read an image file from disk into an :class:`ImagePart`."""
    size = os.path.getsize(path)
    if size > MAX_IMAGE_BYTES:
        raise ValueError(f"image is too large: {size} bytes > {MAX_IMAGE_BYTES}")
    with open(path, "rb") as handle:
        data = handle.read()
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError(f"image is too large: {len(data)} bytes > {MAX_IMAGE_BYTES}")
    return ImagePart(
        data=data,
        mime_type=mime_type or guess_image_mime(path),
        name=os.path.basename(path),
    )


def image_from_base64(
    data: str, mime_type: str = "image/png", name: str | None = None
) -> ImagePart:
    """Decode a base64 payload (ACP ``image`` blocks) into an :class:`ImagePart`.

    Raises ``ValueError`` for a malformed data URI, non-image or oversized
    payloads, or strict base64 failures, so a caller can drop the image instead
    of sending garbage.
    """
    if data.startswith("data:"):
        _, sep, payload = data.partition(",")
        if not sep:
            raise ValueError("data URI has no comma-separated payload")
    else:
        payload = data
    # Base64 payloads are often wrapped across lines; drop whitespace so
    # ``validate=True`` doesn't reject a merely-formatted payload.
    payload = "".join(payload.split())
    if not payload:
        raise ValueError("empty base64 image payload")
    try:
        raw = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"invalid base64 image payload: {exc}") from exc
    if not mime_type or not mime_type.strip().lower().startswith("image/"):
        raise ValueError(f"unsupported image mime type: {mime_type!r}")
    if len(raw) > MAX_IMAGE_BYTES:
        raise ValueError(f"image is too large: {len(raw)} bytes > {MAX_IMAGE_BYTES}")
    return ImagePart(data=raw, mime_type=mime_type, name=name)


@dataclass
class ChatMessage:
    role: str
    content: str
    images: list[ImagePart] = field(default_factory=list)


@dataclass
class Completion:
    content: str
    tokens: int = 0
    cost_usd: float = 0.0
    raw: Any = None


@runtime_checkable
class Completer(Protocol):
    async def complete(self, messages: list[ChatMessage]) -> Completion: ...


@dataclass
class ScriptedModel:
    """Deterministic stub that returns canned assistant replies in order.

    ``stream=True`` (test-only; enabled by ``HARNESS_STREAM`` in ACP sessions)
    emits the reply as several chunks so streaming paths can be exercised.
    """

    responses: list[str]
    name: str = "scripted"
    stream: bool = False
    _i: int = 0

    async def complete(self, messages: list[ChatMessage]) -> Completion:
        return self.complete_sync(messages)

    def complete_sync(self, messages: list[ChatMessage]) -> Completion:
        _ = messages
        if not self.responses:
            return Completion(content="return None")
        idx = min(self._i, len(self.responses) - 1)
        self._i += 1
        return Completion(content=self.responses[idx], tokens=20, cost_usd=0.0)

    def complete_stream_sync(
        self, messages: list[ChatMessage], on_chunk: Any
    ) -> Completion:
        completion = self.complete_sync(messages)
        if not self.stream:
            return completion
        text = completion.content
        step = max(1, len(text) // 4)
        for start in range(0, len(text), step):
            on_chunk(text[start : start + step])
        return completion


@dataclass
class PydanticAIModel:
    """Wrap a Pydantic AI ``Model`` (or model name string) as a Completer."""

    model: str | Model
    _resolved: Model | None = field(default=None, init=False, repr=False)

    def resolve(self) -> Model:
        if self._resolved is None:
            self._resolved = (
                infer_model(self.model) if isinstance(self.model, str) else self.model
            )
        return self._resolved

    async def complete(self, messages: list[ChatMessage]) -> Completion:
        m = self.resolve()
        model_messages = _to_model_messages(messages)
        params = ModelRequestParameters(
            function_tools=[],
            allow_text_output=True,
        )
        try:
            response = await m.request(model_messages, None, params)  # type: ignore[arg-type]
        except TypeError:
            response = await m.request(model_messages, params)  # type: ignore[arg-type]
        if not isinstance(response, ModelResponse):
            response = getattr(response, "model_response", response)
        text = _response_text(response)
        tokens, cost = _usage_tokens(response)
        return Completion(content=text, tokens=tokens, cost_usd=cost, raw=response)

    def complete_stream_sync(
        self, messages: list[ChatMessage], on_chunk: Any
    ) -> Completion:
        """Stream via ``pydantic_ai.direct.model_request_stream_sync``.

        ``StreamedResponseSync`` must be entered, iterated and exited on the
        same thread (this worker thread). Models without ``request_stream``
        raise ``NotImplementedError``; fall back to the non-streaming call,
        emitting the whole reply as a single chunk if nothing was streamed.
        """
        try:
            from pydantic_ai.direct import model_request_stream_sync
        except ImportError:  # pragma: no cover - very old SDK
            completion = self.complete_sync(messages)
            on_chunk(completion.content)
            return completion

        params = ModelRequestParameters(function_tools=[], allow_text_output=True)
        emitted = False

        def emit(text: str) -> None:
            nonlocal emitted
            if text:
                emitted = True
                on_chunk(text)

        try:
            with model_request_stream_sync(
                self.resolve(),
                _to_model_messages(messages),
                model_request_parameters=params,
            ) as stream:
                for event in stream:
                    emit(_stream_event_text(event))
                response = stream.response
        except NotImplementedError:
            completion = self.complete_sync(messages)
            if not emitted:
                emit(completion.content)
            return completion

        if not isinstance(response, ModelResponse):
            response = getattr(response, "model_response", response)
        tokens, cost = _usage_tokens(response)
        return Completion(
            content=_response_text(response),
            tokens=tokens,
            cost_usd=cost,
            raw=response,
        )


def resolve_completer(model: str | Model | Completer) -> Completer:
    # Prefer objects that expose complete_sync (ScriptedModel, GatewayModel, …)
    if callable(getattr(model, "complete_sync", None)):
        return model  # type: ignore[return-value]
    if isinstance(model, Completer) and not isinstance(model, Model):
        return model
    return PydanticAIModel(model=model)  # type: ignore[arg-type]


def _to_model_messages(messages: list[ChatMessage]) -> list[ModelMessage]:
    out: list[ModelMessage] = []
    for msg in messages:
        if msg.role == "system":
            out.append(ModelRequest(parts=[SystemPromptPart(content=msg.content)]))
        elif msg.role == "user":
            out.append(ModelRequest(parts=[UserPromptPart(content=_user_content(msg))]))
        elif msg.role == "assistant":
            out.append(ModelResponse(parts=[TextPart(content=msg.content)]))
        else:
            raise ValueError(f"unknown role: {msg.role}")
    return out


def _user_content(msg: ChatMessage) -> Any:
    """User prompt content: plain text, or text + ``BinaryContent`` images.

    ``pydantic-ai`` is a hard dependency and ``BinaryContent`` is a stable
    top-level export, so it is imported eagerly: an image must never be
    silently dropped.
    """
    if not msg.images:
        return msg.content
    parts: list[Any] = []
    if msg.content:
        parts.append(msg.content)
    for image in msg.images:
        parts.append(BinaryContent(data=image.data, media_type=image.mime_type))
    return parts


def _response_text(response: ModelResponse) -> str:
    """Text parts first; only fall back to thinking parts when text is empty."""
    text_chunks: list[str] = []
    thinking_chunks: list[str] = []
    for part in response.parts:
        content = getattr(part, "content", None)
        if not isinstance(content, str):
            continue
        kind = getattr(part, "part_kind", "")
        if kind == "thinking":
            thinking_chunks.append(content)
        else:
            text_chunks.append(content)
    text = "".join(text_chunks)
    if text.strip():
        return text
    return "".join(thinking_chunks)


def _stream_event_text(event: Any) -> str:
    """Text payload of a Pydantic AI stream event (PartEnd is ignored)."""
    try:
        from pydantic_ai.messages import (
            PartDeltaEvent,
            PartStartEvent,
            TextPart,
            TextPartDelta,
        )
    except ImportError:  # pragma: no cover
        return ""
    if isinstance(event, PartStartEvent) and isinstance(event.part, TextPart):
        return event.part.content or ""
    if isinstance(event, PartDeltaEvent) and isinstance(event.delta, TextPartDelta):
        return event.delta.content_delta or ""
    return ""


def _usage_tokens(response: ModelResponse) -> tuple[int, float]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return 0, 0.0
    total = int(getattr(usage, "total_tokens", 0) or 0)
    if total == 0:
        req = int(
            getattr(usage, "request_tokens", 0)
            or getattr(usage, "input_tokens", 0)
            or 0
        )
        resp = int(
            getattr(usage, "response_tokens", 0)
            or getattr(usage, "output_tokens", 0)
            or 0
        )
        total = req + resp
    details = getattr(usage, "details", None) or {}
    cost = 0.0
    if isinstance(details, dict):
        cost = float(
            details.get("cost_usd")
            or details.get("cost")
            or details.get("total_cost")
            or 0.0
        )
    if cost == 0.0:
        cost = float(getattr(usage, "cost", 0.0) or 0.0)
    return total, cost


async def complete_async(
    model: str | Model | Completer,
    messages: list[ChatMessage],
) -> Completion:
    return await resolve_completer(model).complete(messages)


def complete_sync(
    model: str | Model | Completer,
    messages: list[ChatMessage],
    on_chunk: Any = None,
) -> Completion:
    completer = resolve_completer(model)
    if on_chunk is not None:
        stream = getattr(completer, "complete_stream_sync", None)
        if callable(stream):
            return stream(messages, on_chunk)
    sync = getattr(completer, "complete_sync", None)
    if callable(sync):
        return sync(messages)

    def runner() -> Completion:
        return asyncio.run(completer.complete(messages))

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return runner()

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(runner).result()
