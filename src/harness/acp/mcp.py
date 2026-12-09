"""MCP servers as a tool source for ACP sessions (stdio transport only).

The MCP client lives on its **own** event loop in a dedicated thread. The
``mcp`` SDK's ``stdio_client`` / ``ClientSession`` context managers use anyio
task groups whose cancel scopes must be exited in the task that entered them.
The ACP SDK dispatches every JSON-RPC request in a fresh asyncio task, so an
``AsyncExitStack`` opened on the ACP loop during ``session/new`` could not be
closed from the ``session/close`` task ("Attempted to exit cancel scope in a
different task than it was entered in").

Instead, one thread per ACP session runs that loop's main task, which enters
the contexts, connects, lists tools, waits for a shutdown signal, and closes
everything in the same task. Tool calls from the REPL worker thread bridge back
with :func:`harness.acp.emitter.run_coroutine_with_cancel`; ACP notifications
stay on the ACP loop through the ``SessionEmitter``.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import inspect
import json
import keyword
import logging
import os
import re
import subprocess
import threading
import time
import uuid
from collections.abc import Callable, Mapping
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import Any

from acp.schema import (
    ContentToolCallContent,
    TextContentBlock,
    ToolCallProgress,
    ToolCallStart,
)
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from harness.acp.emitter import SessionEmitter, run_coroutine_with_cancel
from harness.acp.errors import InvokeCancelled

log = logging.getLogger("harness.acp.mcp")

DEFAULT_CONNECT_TIMEOUT = 25.0
DEFAULT_CONNECT_BUDGET = 40.0
DEFAULT_CALL_TIMEOUT = 300.0
DEFAULT_CLOSE_TIMEOUT = 20.0
MAX_RESULT_CHARS = 4_000
MAX_ARG_PREVIEW_CHARS = 500
MAX_DOC_CHARS = 1_500


# ---------------------------------------------------------------------------
# Server specs
# ---------------------------------------------------------------------------
@dataclass
class McpServerSpec:
    """A stdio MCP server from ``session/new``."""

    name: str
    command: str
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)


def _as_mapping(entry: Any) -> dict[str, Any]:
    if isinstance(entry, Mapping):
        return dict(entry)
    dump = getattr(entry, "model_dump", None)
    if callable(dump):
        return dict(dump(mode="python", by_alias=False))
    return {}


def _env_dict(raw: Any) -> dict[str, str]:
    env: dict[str, str] = {}
    for item in raw or []:
        if isinstance(item, Mapping):
            name = item.get("name")
            value = item.get("value", "")
        else:
            name = getattr(item, "name", None)
            value = getattr(item, "value", "")
        if isinstance(name, str) and name:
            env[name] = "" if value is None else str(value)
    return env


def _resolve_command(command: str, args: list[str]) -> tuple[str, list[str]]:
    """Wrap Windows ``.cmd``/``.bat`` shims in ``cmd.exe /d /s /c``.

    Many user MCP servers ship as batch wrappers (``npx.cmd`` and friends);
    CreateProcess cannot execute those directly. ``.exe`` paths (including T3's
    own executable) are passed through untouched.
    """
    if os.name != "nt" or not command.lower().endswith((".cmd", ".bat")):
        return command, list(args)
    comspec = os.environ.get("COMSPEC") or "cmd.exe"
    inner = subprocess.list2cmdline([command, *args])
    return comspec, ["/d", "/s", "/c", inner]


def normalize_servers(raw: Any) -> tuple[list[McpServerSpec], list[str]]:
    """Split ``session/new`` ``mcpServers`` into stdio specs and skipped names.

    Accepts Pydantic models (ACP schema) or plain dicts. Only stdio entries are
    supported; HTTP/SSE/ACP transports are reported for logging, never failing
    the session. Environment *values* are never logged (they hold credentials).
    """
    specs: list[McpServerSpec] = []
    skipped: list[str] = []
    for entry in raw or []:
        data = _as_mapping(entry)
        name = str(data.get("name") or "mcp")
        transport = data.get("type")
        command = data.get("command")
        if transport is not None and transport != "stdio":
            skipped.append(f"{name} ({transport})")
            continue
        if not command:
            skipped.append(f"{name} (no command)")
            continue
        args = data.get("args") or []
        specs.append(
            McpServerSpec(
                name=name,
                command=str(command),
                args=[str(arg) for arg in args],
                env=_env_dict(data.get("env")),
            )
        )
    return specs, skipped


# ---------------------------------------------------------------------------
# Name / signature helpers
# ---------------------------------------------------------------------------
def _identifier(text: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z_]+", "_", text).strip("_").lower()
    if not cleaned:
        return "x"
    if cleaned[0].isdigit():
        cleaned = f"_{cleaned}"
    if keyword.iskeyword(cleaned):
        cleaned = f"{cleaned}_"
    return cleaned


def _unique(base: str, used: set[str]) -> str:
    name = base
    suffix = 2
    while name in used:
        name = f"{base}_{suffix}"
        suffix += 1
    used.add(name)
    return name


_JSON_TYPES: dict[str, type] = {
    "string": str,
    "integer": int,
    "number": float,
    "boolean": bool,
    "array": list,
    "object": dict,
}


def _schema_type(schema: Mapping[str, Any]) -> str | None:
    """First non-null JSON type, following ``anyOf``/``oneOf``/``allOf``."""
    if not isinstance(schema, Mapping):
        return None
    kind = schema.get("type")
    if isinstance(kind, list):
        kinds = [item for item in kind if item != "null"]
        return str(kinds[0]) if kinds else None
    if kind:
        return str(kind)
    for key in ("anyOf", "oneOf", "allOf"):
        options = schema.get(key)
        if isinstance(options, list):
            for option in options:
                inner = _schema_type(option)
                if inner is not None:
                    return inner
    if isinstance(schema.get("enum"), list):
        return "enum"
    return None


def _annotation(schema: Mapping[str, Any]) -> Any:
    return _JSON_TYPES.get(_schema_type(schema) or "", Any)


def _type_label(schema: Mapping[str, Any]) -> str:
    kind = _schema_type(schema)
    if kind == "array":
        items = schema.get("items")
        item_kind = _schema_type(items) if isinstance(items, Mapping) else None
        return f"list[{item_kind or 'any'}]"
    return kind or "any"


def _arguments_summary(
    properties: Mapping[str, Any],
    required: set[str],
    safe_by_original: Mapping[str, str] | None = None,
) -> str:
    if not properties:
        return "none"
    labels = safe_by_original or {}
    parts: list[str] = []
    for name, schema in properties.items():
        schema = schema if isinstance(schema, Mapping) else {}
        optional = name not in required
        suffix = "?" if optional else ""
        # Use the de-duplicated Python name so colliding properties (``a-b``
        # vs ``a_b``) are distinguishable in the docstring.
        label = labels.get(name) or _identifier(name)
        parts.append(f"{label}:{_type_label(schema)}{suffix}")
    return ", ".join(parts)


def _short(text: str, limit: int) -> str:
    squashed = " ".join((text or "").split())
    if len(squashed) <= limit:
        return squashed
    return squashed[: limit - 1] + "…"


# ---------------------------------------------------------------------------
# Result rendering
# ---------------------------------------------------------------------------
def _render_result(result: Any) -> str:
    parts: list[str] = []
    text_parts: list[str] = []
    for item in getattr(result, "content", None) or []:
        kind = getattr(item, "type", None)
        if kind == "text":
            text = str(getattr(item, "text", ""))
            text_parts.append(text)
            parts.append(text)
        elif kind in {"image", "audio"}:
            data = getattr(item, "data", "") or ""
            parts.append(
                f"[{kind} {getattr(item, 'mime_type', 'unknown')}, "
                f"{len(data)} base64 chars omitted]"
            )
        elif kind == "resource_link":
            parts.append(
                f"[resource_link {getattr(item, 'name', '')} "
                f"<{getattr(item, 'uri', '')}>]"
            )
        elif kind == "resource":
            resource = getattr(item, "resource", None)
            uri = getattr(resource, "uri", "")
            text = getattr(resource, "text", None)
            if text is not None:
                parts.append(f"[resource {uri}]\n{text}")
            else:
                blob = getattr(resource, "blob", "") or ""
                parts.append(
                    f"[binary resource {uri}, {len(blob)} base64 chars omitted]"
                )
        else:
            parts.append(str(item))

    structured = getattr(result, "structured_content", None)
    if structured is not None:
        # Scalar tools mirror their text as {"result": ...}; don't repeat it.
        mirrored = (
            isinstance(structured, Mapping)
            and len(structured) == 1
            and len(text_parts) == 1
            and structured.get("result") == text_parts[0]
        )
        if not mirrored:
            try:
                parts.append(
                    json.dumps(structured, indent=2, ensure_ascii=False, default=repr)
                )
            except Exception:  # noqa: BLE001 - structured content is best effort
                parts.append(repr(structured))

    text = "\n".join(part for part in parts if part)
    if not text:
        text = "(no content)"
    if len(text) > MAX_RESULT_CHARS:
        text = text[:MAX_RESULT_CHARS] + "\n… [truncated]"
    return text


# ---------------------------------------------------------------------------
# Manager
# ---------------------------------------------------------------------------
class McpManager:
    """Owns one thread/event loop with all MCP client sessions for a session."""

    def __init__(
        self,
        specs: list[McpServerSpec],
        cwd: str,
        *,
        connect_timeout: float = DEFAULT_CONNECT_TIMEOUT,
        connect_budget: float = DEFAULT_CONNECT_BUDGET,
        call_timeout: float = DEFAULT_CALL_TIMEOUT,
        close_timeout: float = DEFAULT_CLOSE_TIMEOUT,
    ) -> None:
        self._specs = list(specs)
        self._cwd = cwd
        self._connect_timeout = connect_timeout
        self._connect_budget = connect_budget
        self._call_timeout = call_timeout
        self._close_timeout = close_timeout

        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._shutdown: asyncio.Event | None = None
        self._ready: Any = None  # concurrent.futures.Future
        self._sessions: dict[str, ClientSession] = {}
        self._tools: list[tuple[str, Any]] = []
        self._bound_names: dict[tuple[str, str], str] = {}
        self._state_lock = threading.Lock()
        self._closed = False

    # -- lifecycle ----------------------------------------------------------
    def start(self) -> None:
        """Start the MCP thread and wait (bounded) until tools are listed.

        A manager closed before ``start`` stays closed and starts no thread.
        """
        with self._state_lock:
            if self._closed or self._thread is not None or not self._specs:
                return
            # Created here (not inside the loop) so ``close()`` can always
            # signal shutdown, even if it races with connection setup.
            self._shutdown = asyncio.Event()
            self._ready = concurrent.futures.Future()
            self._thread = threading.Thread(
                target=self._thread_main, name="harness-acp-mcp", daemon=True
            )
            self._thread.start()
        try:
            self._ready.result(timeout=self._connect_budget)
        except concurrent.futures.TimeoutError:
            log.warning(
                "MCP initialization exceeded %ss; continuing without waiting "
                "for the remaining servers",
                self._connect_budget,
            )
        except Exception:  # noqa: BLE001 - session/new must not fail on MCP
            log.warning("MCP initialization failed", exc_info=True)

    def close(self) -> None:
        """Signal the MCP loop to exit and join the thread (bounded, idempotent).

        Safe before ``start`` (nothing to stop) and while ``start`` is still
        connecting: the loop notices ``_closed`` and unwinds in its own task.
        """
        self._closed = True
        with self._state_lock:
            loop, thread, shutdown = self._loop, self._thread, self._shutdown
        if loop is not None and shutdown is not None:
            with contextlib.suppress(RuntimeError):
                # Loop already closed/gone: the daemon thread exits on its own.
                loop.call_soon_threadsafe(shutdown.set)
        if thread is not None and thread.is_alive():
            thread.join(timeout=self._close_timeout)
            if thread.is_alive():
                log.warning("MCP thread did not stop within %ss", self._close_timeout)
        self._sessions = {}
        self._tools = []

    # -- MCP thread ---------------------------------------------------------
    def _thread_main(self) -> None:
        try:
            asyncio.run(self._loop_main())
        except BaseException:  # noqa: BLE001 - thread must never crash loudly
            log.debug("MCP thread exited with an error", exc_info=True)

    async def _loop_main(self) -> None:
        self._loop = asyncio.get_running_loop()
        shutdown = self._shutdown
        if shutdown is None:  # pragma: no cover - start() always creates it
            shutdown = self._shutdown = asyncio.Event()
        stack = AsyncExitStack()
        try:
            if self._closed:
                return
            await stack.__aenter__()
            for spec in self._specs:
                if self._closed:
                    break
                try:
                    session = await self._connect(stack, spec)
                except Exception:  # noqa: BLE001 - one bad server is not fatal
                    log.warning(
                        "MCP server %r failed to start; skipping it",
                        spec.name,
                        exc_info=True,
                    )
                    continue
                self._sessions[spec.name] = session
                try:
                    listed = await asyncio.wait_for(
                        session.list_tools(), timeout=self._connect_timeout
                    )
                except Exception:  # noqa: BLE001
                    log.warning(
                        "MCP server %r failed to list tools", spec.name, exc_info=True
                    )
                    continue
                for tool in getattr(listed, "tools", None) or []:
                    self._tools.append((spec.name, tool))
            self._assign_names()
            log.info(
                "MCP ready: %d server(s), %d tool(s)",
                len(self._sessions),
                len(self._tools),
            )
            self._signal_ready()
            if not self._closed:
                await shutdown.wait()
        finally:
            # Close in the same task that entered the contexts (anyio requires it).
            try:
                await asyncio.wait_for(
                    stack.aclose(), timeout=self._close_timeout
                )
            except BaseException:  # noqa: BLE001
                log.debug("error while closing MCP sessions", exc_info=True)
            self._sessions = {}
            self._tools = []
            self._loop = None
            self._signal_ready()

    async def _connect(
        self, stack: AsyncExitStack, spec: McpServerSpec
    ) -> ClientSession:
        env = {**os.environ}
        env.update(spec.env)
        command, args = _resolve_command(spec.command, spec.args)
        params = StdioServerParameters(
            command=command,
            args=args,
            env=env,
            cwd=self._cwd,
        )
        # Enter the contexts in this task so they are exited here too.
        server_stack = AsyncExitStack()
        await server_stack.__aenter__()
        try:
            read, write = await server_stack.enter_async_context(stdio_client(params))
            session = await server_stack.enter_async_context(ClientSession(read, write))
            await asyncio.wait_for(session.initialize(), timeout=self._connect_timeout)
        except BaseException:
            with contextlib.suppress(BaseException):
                await asyncio.wait_for(
                    server_stack.aclose(), timeout=self._connect_timeout
                )
            raise
        stack.push_async_callback(server_stack.aclose)
        return session

    def _signal_ready(self) -> None:
        ready = self._ready
        if ready is not None and not ready.done():
            ready.set_result(None)

    def _assign_names(self) -> None:
        used: set[str] = set()
        self._bound_names = {}
        for server, tool in self._tools:
            base = (
                f"mcp_{_identifier(server)}_{_identifier(getattr(tool, 'name', 'tool'))}"
            )
            self._bound_names[(server, getattr(tool, "name", ""))] = _unique(base, used)

    # -- binding ------------------------------------------------------------
    def bind(
        self,
        emitter: SessionEmitter,
        cancel_event: threading.Event | None = None,
        trace: Any = None,
    ) -> dict[str, Callable[..., Any]]:
        """Return ``{python_name: callable}`` for every discovered MCP tool."""
        bound: dict[str, Callable[..., Any]] = {}
        for server, tool in self._tools:
            session = self._sessions.get(server)
            if session is None:
                continue
            name = self._bound_names.get((server, getattr(tool, "name", "")))
            if name is None:
                continue
            bound[name] = _bound_tool(
                manager=self,
                session=session,
                server=server,
                tool=tool,
                emitter=emitter,
                cancel_event=cancel_event,
                trace=trace,
            )
        return bound

    def describe(self) -> list[str]:
        """Human-readable list of available MCP tools (for logging)."""
        return [
            f"{server}/{getattr(tool, 'name', '?')}"
            for server, tool in self._tools
        ]

    # -- calls --------------------------------------------------------------
    def _call(
        self,
        session: ClientSession,
        tool_name: str,
        arguments: dict[str, Any],
        cancel_event: threading.Event | None,
    ) -> Any:
        loop = self._loop
        if loop is None:
            raise RuntimeError("MCP event loop is not running")
        return run_coroutine_with_cancel(
            loop,
            lambda: session.call_tool(tool_name, arguments),
            timeout=self._call_timeout,
            cancel_event=cancel_event,
            label=f"MCP tool {tool_name}",
        )


def _bound_tool(
    *,
    manager: McpManager,
    session: ClientSession,
    server: str,
    tool: Any,
    emitter: SessionEmitter,
    cancel_event: threading.Event | None,
    trace: Any = None,
) -> Callable[..., Any]:
    schema = getattr(tool, "input_schema", None) or {}
    properties: Mapping[str, Any] = schema.get("properties") or {}
    required = {name for name in (schema.get("required") or []) if isinstance(name, str)}

    # sanitized python parameter -> original JSON property
    param_map: dict[str, str] = {}
    safe_by_original: dict[str, str] = {}
    used: set[str] = set()
    parameters: list[inspect.Parameter] = []
    for original, prop in properties.items():
        safe = _unique(_identifier(original), used)
        param_map[safe] = original
        safe_by_original[original] = safe
        prop = prop if isinstance(prop, Mapping) else {}
        parameters.append(
            inspect.Parameter(
                safe,
                inspect.Parameter.KEYWORD_ONLY,
                default=(
                    inspect.Parameter.empty if original in required else None
                ),
                annotation=_annotation(prop),
            )
        )
    signature = inspect.Signature(parameters)

    tool_name = getattr(tool, "name", "tool")
    description = _short(getattr(tool, "description", "") or "", MAX_DOC_CHARS // 2)
    description = description.rstrip(".")
    args_summary = _short(
        _arguments_summary(properties, required, safe_by_original), 800
    )
    doc = f"MCP {server}/{tool_name}"
    if description:
        doc += f" — {description}"
    doc += f". Args: {args_summary}"
    annotations = getattr(tool, "annotations", None)
    read_only = bool(getattr(annotations, "read_only_hint", False))

    def call(**kwargs: Any) -> str:
        arguments: dict[str, Any] = {}
        for safe, value in kwargs.items():
            original = param_map.get(safe)
            if original is None:
                raise TypeError(f"unexpected keyword argument {safe!r}")
            if value is None and original not in required:
                continue
            arguments[original] = value

        call_id = f"tool_{uuid.uuid4().hex[:12]}"
        started = time.monotonic()

        def _trace(kind: str, **fields: Any) -> None:
            if trace is not None:
                trace.write(kind, **fields)

        # Keep the ACP rawInput small even if an argument is a file body.
        display_args = {
            name: (
                value
                if not isinstance(value, str) or len(value) <= MAX_ARG_PREVIEW_CHARS
                else value[:MAX_ARG_PREVIEW_CHARS] + "… [truncated for display]"
            )
            for name, value in arguments.items()
        }
        emitter.update(
            ToolCallStart(
                tool_call_id=call_id,
                title=f"{server}: {tool_name}",
                name=f"mcp__{server}__{tool_name}",
                kind="read" if read_only else "other",
                status="in_progress",
                raw_input={
                    "server": server,
                    "tool": tool_name,
                    "arguments": display_args,
                },
                field_meta={
                    "is_mcp_tool_call": True,
                    "server": server,
                    "tool": tool_name,
                },
            )
        )

        def duration_ms() -> int:
            return int((time.monotonic() - started) * 1000)

        try:
            result = manager._call(session, tool_name, arguments, cancel_event)
        except InvokeCancelled:
            _trace(
                "tool",
                tool=f"{server}/{tool_name}",
                args=arguments,
                error="cancelled",
                duration_ms=duration_ms(),
            )
            raise
        except Exception as exc:  # noqa: BLE001 - transport failure becomes text
            message = f"MCP error: {type(exc).__name__}: {exc}"
            emitter.update(
                ToolCallProgress(
                    tool_call_id=call_id,
                    status="failed",
                    content=[
                        ContentToolCallContent(
                            content=TextContentBlock(text=_short(message, 4_000))
                        )
                    ],
                    raw_output={"error": str(exc)},
                )
            )
            _trace(
                "tool",
                tool=f"{server}/{tool_name}",
                args=arguments,
                error=f"{type(exc).__name__}: {exc}",
                duration_ms=duration_ms(),
            )
            return message

        text = _render_result(result)
        if getattr(result, "is_error", False):
            message = f"MCP error: {text}"
            emitter.update(
                ToolCallProgress(
                    tool_call_id=call_id,
                    status="failed",
                    content=[
                        ContentToolCallContent(
                            content=TextContentBlock(
                                text=_short(message, MAX_RESULT_CHARS)
                            )
                        )
                    ],
                    raw_output=_short(text, MAX_RESULT_CHARS),
                )
            )
            _trace(
                "tool",
                tool=f"{server}/{tool_name}",
                args=arguments,
                result=text,
                is_error=True,
                duration_ms=duration_ms(),
            )
            return message

        display = _short(text, MAX_RESULT_CHARS)
        emitter.update(
            ToolCallProgress(
                tool_call_id=call_id,
                status="completed",
                content=[ContentToolCallContent(content=TextContentBlock(text=display))],
                raw_output=display,
            )
        )
        _trace(
            "tool",
            tool=f"{server}/{tool_name}",
            args=arguments,
            result=text,
            duration_ms=duration_ms(),
        )
        return text

    call.__name__ = manager._bound_names.get((server, tool_name), "mcp_tool")
    call.__qualname__ = call.__name__
    call.__signature__ = signature  # type: ignore[attr-defined]
    call.__doc__ = doc
    return call
