"""Harness hooks that translate invoke events into ACP notifications."""

from __future__ import annotations

import logging
import time
from typing import Any

from acp.schema import AgentMessageChunk, AgentThoughtChunk, TextContentBlock

from harness.acp.emitter import SessionEmitter
from harness.acp.errors import InvokeCancelled
from harness.hooks.base import (
    KIND_AFTER_EXEC,
    KIND_AFTER_LLM,
    KIND_BEFORE_EXEC,
    KIND_BEFORE_LLM,
    KIND_LLM_CHUNK,
    Effect,
    Event,
)

log = logging.getLogger("harness.acp.hooks")

# ACP payload caps: keep what T3 renders small; the JSONL trace keeps the full
# data. Large thoughts/tool output make T3's session tab slow to render.
MAX_THOUGHT_CHARS = 4_000
MAX_EXEC_CHARS = 2_000
MAX_ERROR_CHARS = 2_000
# Streaming thoughts are rare and bounded: ~1 update/sec or every 2000 chars,
# capped to MAX_STREAM_CHARS per step.
STREAM_FLUSH_INTERVAL = 1.0
STREAM_FLUSH_CHARS = 2_000
MAX_STREAM_CHARS = 8_000

__all__ = ["AcpUpdateHook", "CancelHook", "InvokeCancelled"]


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n… [truncated, {len(text)} chars total]"


def _text_chunk(text: str, message_id: str) -> AgentMessageChunk:
    return AgentMessageChunk(
        content=TextContentBlock(text=text), message_id=message_id
    )


class AcpUpdateHook:
    """Forward harness events to the client as ``session/update`` notifications.

    Model output is streamed: a heartbeat at ``before_llm``, coalesced
    ``agent_thought_chunk`` updates from ``llm_chunk`` deltas, and (for models
    without streaming) the existing one-shot thought at ``after_llm``.
    """

    wants_llm_chunks = True

    def __init__(self, emitter: SessionEmitter) -> None:
        self._emitter = emitter
        self._seq = 0
        self._chunk_buf: list[str] = []
        self._chunk_chars = 0
        self._chunk_step: tuple[int, int] | None = None
        self._last_flush = 0.0
        self._streamed = False
        self._streamed_chars = 0

    def name(self) -> str:  # noqa: D102 - Hook protocol
        return "acp_update"

    def _next_id(self, prefix: str, event: Event) -> str:
        self._seq += 1
        return f"{prefix}-{event.step}-{event.depth}-{self._seq}"

    def handle(self, event: Event) -> Effect:  # noqa: D102 - Hook protocol
        try:
            self._handle(event)
        except Exception:  # noqa: BLE001 - notifications must never break the loop
            log.warning("ACP update hook failed", exc_info=True)
        return Effect()

    def _handle(self, event: Event) -> None:
        if event.kind == KIND_BEFORE_LLM:
            self._begin_step(event)
            return

        if event.kind == KIND_LLM_CHUNK:
            self._buffer_chunk(event)
            return

        if event.kind == KIND_AFTER_LLM:
            streamed = self._flush()
            if not streamed and (event.message or "").strip():
                self._emitter.update(
                    AgentThoughtChunk(
                        content=TextContentBlock(
                            text=_truncate(event.message, MAX_THOUGHT_CHARS)
                        ),
                        message_id=self._next_id("step", event),
                    )
                )
            self._chunk_step = None
            return

        if event.kind == KIND_AFTER_EXEC:
            # A cancelled turn is reported by the prompt handler; the REPL
            # traceback for InvokeCancelled must not reach the client.
            if isinstance(event.error, InvokeCancelled):
                return
            stdout = (event.metadata or {}).get("stdout") or ""
            if stdout.strip():
                self._emitter.update(
                    _text_chunk(
                        f"```\n{_truncate(stdout, MAX_EXEC_CHARS)}\n```",
                        self._next_id("exec", event),
                    )
                )
            if event.error is not None:
                detail = f"{type(event.error).__name__}: {event.error}"
                self._emitter.update(
                    _text_chunk(
                        _truncate(f"**Execution error:** {detail}", MAX_ERROR_CHARS),
                        self._next_id("exec-error", event),
                    )
                )

    # -- streaming state ----------------------------------------------------
    def _begin_step(self, event: Event) -> None:
        self._chunk_buf = []
        self._chunk_chars = 0
        self._chunk_step = (event.step, event.depth)
        self._last_flush = time.monotonic()
        self._streamed = False
        self._streamed_chars = 0
        # Cheap heartbeat so the client shows activity before the first token.
        self._emitter.update(
            AgentThoughtChunk(
                content=TextContentBlock(text=f"Model step {event.step}…"),
                message_id=f"step-{event.step}-{event.depth}-start",
            )
        )

    def _buffer_chunk(self, event: Event) -> None:
        key = (event.step, event.depth)
        if key != self._chunk_step:
            # Chunks without a matching before_llm (defensive): start fresh.
            self._chunk_step = key
            self._chunk_buf = []
            self._chunk_chars = 0
            self._last_flush = time.monotonic()
            self._streamed = False
            self._streamed_chars = 0
        text = event.message or ""
        if not text:
            return
        if self._streamed_chars >= MAX_STREAM_CHARS:
            # Per-step stream cap reached: stop sending (trace keeps the rest).
            return
        self._chunk_buf.append(text)
        self._chunk_chars += len(text)
        now = time.monotonic()
        if (
            self._chunk_chars >= STREAM_FLUSH_CHARS
            or now - self._last_flush >= STREAM_FLUSH_INTERVAL
        ):
            self._flush()

    def _flush(self) -> bool:
        """Send buffered deltas as one thought chunk; returns ``streamed``."""
        if not self._chunk_buf:
            return self._streamed
        text = "".join(self._chunk_buf)
        self._chunk_buf = []
        self._chunk_chars = 0
        self._last_flush = time.monotonic()
        self._streamed = True
        remaining = MAX_STREAM_CHARS - self._streamed_chars
        if remaining <= 0:
            return True
        if len(text) > remaining:
            text = text[:remaining] + "\n… [stream truncated; see the local trace]"
            self._streamed_chars = MAX_STREAM_CHARS
        else:
            self._streamed_chars += len(text)
        step, depth = self._chunk_step or (0, 0)
        self._emitter.update(
            AgentThoughtChunk(
                content=TextContentBlock(text=text),
                message_id=f"step-{step}-{depth}",
            )
        )
        return True


class CancelHook:
    """Abort the sync agent loop at the next step boundary after cancellation."""

    def __init__(self, cancel_event: Any) -> None:
        self._cancel_event = cancel_event

    def name(self) -> str:  # noqa: D102 - Hook protocol
        return "acp_cancel"

    def handle(self, event: Event) -> Effect:  # noqa: D102 - Hook protocol
        # Cancellation is only observable between steps for non-streaming model
        # calls; streamed chunks are checked mid-flight (KIND_LLM_CHUNK), which
        # closes the HTTP stream promptly.
        if event.kind in {
            KIND_BEFORE_LLM,
            KIND_LLM_CHUNK,
            KIND_AFTER_LLM,
            KIND_BEFORE_EXEC,
        }:
            if self._cancel_event.is_set():
                raise InvokeCancelled("prompt cancelled by ACP client")
        elif event.kind == KIND_AFTER_EXEC:
            # Tool-level cancellation surfaces as an InvokeCancelled error (the
            # REPL catches it); stop the turn instead of running another step.
            if self._cancel_event.is_set() or isinstance(
                event.error, InvokeCancelled
            ):
                raise InvokeCancelled("prompt cancelled by ACP client")
        return Effect()
