"""Thread-safe bridge from sync hook/tool threads to the async ACP connection.

Harness hooks and REPL tools run synchronously inside a worker thread (the
``asyncio.to_thread`` call in :meth:`harness.acp.agent.AcpAgent.prompt`), while
the ACP connection lives on the event loop. ``SessionEmitter`` hands work to
the loop with :func:`asyncio.run_coroutine_threadsafe` and blocks the worker
thread until the coroutine finishes.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import threading
import time
from collections.abc import Callable
from typing import Any

from acp.schema import (
    PermissionOption,
    RequestPermissionResponse,
    ToolCallUpdate,
)

from harness.acp.errors import InvokeCancelled

log = logging.getLogger("harness.acp.emitter")

DEFAULT_UPDATE_TIMEOUT = 30.0
DEFAULT_PERMISSION_TIMEOUT = 600.0
POLL_INTERVAL = 0.2


def run_coroutine_with_cancel(
    loop: asyncio.AbstractEventLoop,
    make_coro: Callable[[], Any],
    *,
    timeout: float,
    cancel_event: threading.Event | None = None,
    label: str = "operation",
) -> Any:
    """Run ``make_coro()`` on ``loop`` from the current thread, poll for cancel.

    Blocking ``future.result(timeout)`` cannot observe a threading flag, so the
    wait is polled: a ``session/cancel`` aborts promptly, and the overall
    ``timeout`` is a backstop for a hung peer.
    """
    try:
        running = asyncio.get_running_loop()
    except RuntimeError:
        running = None
    if running is loop:
        # Calling back into the loop we are blocking on would deadlock.
        raise RuntimeError(f"{label} must not be awaited from its own event loop")

    future = asyncio.run_coroutine_threadsafe(make_coro(), loop)
    deadline = time.monotonic() + timeout
    while True:
        if cancel_event is not None and cancel_event.is_set():
            future.cancel()
            raise InvokeCancelled(f"{label} cancelled by client")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            future.cancel()
            raise TimeoutError(f"{label} did not finish within {timeout:g}s")
        try:
            return future.result(timeout=min(POLL_INTERVAL, remaining))
        except TimeoutError:
            if future.done():
                # The coroutine itself failed with TimeoutError: surface it.
                raise
            continue
        except (concurrent.futures.CancelledError, asyncio.CancelledError):
            # ``run_coroutine_threadsafe`` futures raise the
            # ``concurrent.futures`` class (a distinct type from the asyncio
            # one), e.g. when the peer cancelled the request.
            raise InvokeCancelled(f"{label} cancelled") from None


class SessionEmitter:
    """Send ACP notifications / requests from a synchronous worker thread."""

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        conn: Any,
        session_id: str,
        *,
        update_timeout: float = DEFAULT_UPDATE_TIMEOUT,
        permission_timeout: float = DEFAULT_PERMISSION_TIMEOUT,
        cancel_event: threading.Event | None = None,
    ) -> None:
        self._loop = loop
        self._conn = conn
        self._session_id = session_id
        self._update_timeout = update_timeout
        self._permission_timeout = permission_timeout
        self._cancel_event = cancel_event

    # -- generic plumbing ---------------------------------------------------
    def _check_thread(self) -> None:
        if self._conn is None or self._loop is None:
            raise RuntimeError("ACP connection is not ready")
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is self._loop:
            # Calling back into the loop we are blocking on would deadlock.
            # This only happens if an emitter is misused from an async context.
            raise RuntimeError(
                "SessionEmitter must not be called from the event loop thread"
            )

    def _submit(self, make_coro: Callable[[], Any], timeout: float) -> Any:
        self._check_thread()
        future = asyncio.run_coroutine_threadsafe(make_coro(), self._loop)
        return future.result(timeout=timeout)

    # -- notifications ------------------------------------------------------
    def update(self, update: Any) -> None:
        """Send a ``session/update`` notification; failures are logged only."""
        try:
            self._submit(
                lambda: self._conn.session_update(self._session_id, update),
                self._update_timeout,
            )
        except Exception:  # noqa: BLE001 - a lost notification must not break the loop
            log.warning("failed to send ACP session update", exc_info=True)

    # -- client requests ----------------------------------------------------
    def request_permission(
        self, tool_call: ToolCallUpdate, options: list[PermissionOption]
    ) -> RequestPermissionResponse:
        """Ask the client for permission; errors propagate to the tool/model.

        The wait is polled so a ``session/cancel`` arriving while the client
        holds the dialog aborts the prompt instead of hanging until the timeout.
        """
        self._check_thread()
        return run_coroutine_with_cancel(
            self._loop,
            lambda: self._conn.request_permission(
                session_id=self._session_id,
                tool_call=tool_call,
                options=options,
            ),
            timeout=self._permission_timeout,
            cancel_event=self._cancel_event,
            label="permission request",
        )

    def read_text_file(self, path: str) -> str:
        """Read a file through the client (``fs/read_text_file``)."""
        response = self._submit(
            lambda: self._conn.read_text_file(session_id=self._session_id, path=path),
            self._update_timeout,
        )
        content = getattr(response, "content", None)
        if content is None and isinstance(response, dict):
            content = response.get("content")
        return "" if content is None else str(content)

    def write_text_file(self, path: str, content: str) -> None:
        """Write a file through the client (``fs/write_text_file``)."""
        self._submit(
            lambda: self._conn.write_text_file(
                session_id=self._session_id, path=path, content=content
            ),
            self._update_timeout,
        )
