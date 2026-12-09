"""Stdio streams pinned to the real stdout/stderr.

The harness REPL runs every cell inside ``contextlib.redirect_stdout``, which
rebinds the process-wide ``sys.stdout`` to a ``StringIO``. The ACP SDK's default
stdio transport looks up ``sys.stdout`` at write time, so a ``session/update``
emitted from a tool would hit a ``StringIO`` (no ``.buffer``) and kill the
connection.

``stdio_streams`` below captures the real streams at startup and writes through
them, so JSON-RPC frames stay on the real stdout no matter what the REPL does.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import sys
import threading
from typing import Any

log = logging.getLogger("harness.acp.stdio")


class _BinarySink:
    """Write bytes to a text stream's binary buffer (captured at startup)."""

    def __init__(self, stream: Any) -> None:
        self._stream = stream
        self._buffer = getattr(stream, "buffer", None)

    def write(self, data: bytes) -> None:
        if self._buffer is not None:
            self._buffer.write(data)
            self._buffer.flush()
            return
        self._stream.write(data.decode("utf-8"))
        self._stream.flush()

    def flush(self) -> None:
        with contextlib.suppress(Exception):
            if self._buffer is not None:
                self._buffer.flush()
            else:
                self._stream.flush()


class _WriteProtocol(asyncio.streams.FlowControlMixin):
    def __init__(self) -> None:
        loop = asyncio.get_running_loop()
        super().__init__(loop=loop)
        closed = loop.create_future()
        closed.add_done_callback(
            lambda future: None if future.cancelled() else future.exception()
        )
        self.closed = closed

    def connection_lost(self, exc: Exception | None) -> None:
        super().connection_lost(exc)
        if not self.closed.done():
            if exc is None:
                self.closed.set_result(None)
            else:
                self.closed.set_exception(exc)

    def _get_close_waiter(self, stream: asyncio.StreamWriter) -> asyncio.Future[None]:
        return self.closed


class _StdoutTransport(asyncio.BaseTransport):
    def __init__(self, protocol: _WriteProtocol, sink: _BinarySink) -> None:
        self._protocol = protocol
        self._sink = sink
        self._closing = False

    def write(self, data: bytes) -> None:  # type: ignore[override]
        if self._closing:
            return
        try:
            self._sink.write(data)
        except Exception as exc:  # noqa: BLE001 - report to the protocol, not raise
            log.exception("error writing to stdout")
            self._closing = True
            self._protocol.connection_lost(exc)

    def can_write_eof(self) -> bool:  # type: ignore[override]
        return False

    def is_closing(self) -> bool:  # type: ignore[override]
        return self._closing

    def close(self) -> None:  # type: ignore[override]
        if self._closing:
            return
        self._closing = True
        self._sink.flush()
        self._protocol.connection_lost(None)

    def abort(self) -> None:  # type: ignore[override]
        self.close()

    def get_extra_info(self, name: str, default: Any = None) -> Any:  # type: ignore[override]
        return default


def _feed_stdin(
    loop: asyncio.AbstractEventLoop,
    reader: asyncio.StreamReader,
    stream: Any,
) -> None:
    buffer = getattr(stream, "buffer", None) or stream

    def pump() -> None:
        try:
            while True:
                data = buffer.readline()
                if not data:
                    break
                if isinstance(data, str):
                    data = data.encode("utf-8")
                loop.call_soon_threadsafe(reader.feed_data, data)
        finally:
            loop.call_soon_threadsafe(reader.feed_eof)

    threading.Thread(target=pump, name="harness-acp-stdin", daemon=True).start()


async def stdio_streams(
    limit: int | None = None,
    *,
    stdout: Any = None,
) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    """Return ``(reader, writer)`` bound to stdin and the given output stream.

    ``stdout`` defaults to the current ``sys.stdout`` and is captured here so
    later rebindings (REPL ``redirect_stdout``, safety redirects) cannot move
    JSON-RPC frames off the real stdout.
    """
    loop = asyncio.get_running_loop()
    reader = (
        asyncio.StreamReader(limit=limit)
        if limit is not None
        else asyncio.StreamReader()
    )
    _feed_stdin(loop, reader, sys.stdin)

    sink = _BinarySink(sys.stdout if stdout is None else stdout)
    protocol = _WriteProtocol()
    transport = _StdoutTransport(protocol, sink)
    writer = asyncio.StreamWriter(transport, protocol, None, loop)
    return reader, writer
