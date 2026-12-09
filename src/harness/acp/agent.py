"""ACP agent implementation backed by the harness ``invoke`` loop."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import traceback
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from acp import (
    PROTOCOL_VERSION,
    Agent,
    InitializeResponse,
    NewSessionResponse,
    PromptResponse,
    RequestError,
    SetSessionConfigOptionResponse,
)
from acp.schema import (
    AgentCapabilities,
    AgentMessageChunk,
    Implementation,
    LoadSessionResponse,
    PromptCapabilities,
    ResumeSessionResponse,
    SessionCapabilities,
    SessionCloseCapabilities,
    SessionResumeCapabilities,
    TextContentBlock,
    UserMessageChunk,
)

import harness
from harness.acp.emitter import SessionEmitter
from harness.acp.errors import InvokeCancelled
from harness.acp.hooks import AcpUpdateHook, CancelHook
from harness.acp.mcp import McpManager, normalize_servers
from harness.acp.session import (
    HISTORY_MAX_TURNS,
    MAX_STEPS_CONFIG_ID,
    MODEL_CONFIG_ID,
    SESSION_DIR_ENV,
    AcpProtocol,
    ImageExtraction,
    Session,
    SessionHistoryStore,
    apply_initial_config_options,
    build_config_options,
    build_task,
    describe_blocks,
    extract_images_detailed,
    load_model_catalog,
    new_session_id,
    parse_exec_timeout,
    parse_max_steps,
    parse_recursion,
)
from harness.acp.tools import Toolbox, find_shell
from harness.acp.trace import LOG_DIR_ENV, SessionTrace, TraceHook
from harness.config import ConfigOverride, configure, push_scoped_hooks
from harness.invoke import invoke
from harness.scope import scope

log = logging.getLogger("harness.acp")

MAX_FINAL_CHARS = 20_000


def render_value(value: Any) -> str:
    """Render an ``invoke`` return value as display text."""
    if isinstance(value, str):
        return value
    if value is None:
        return "Done."
    try:
        text = json.dumps(value, indent=2, ensure_ascii=False, default=repr)
    except Exception:  # noqa: BLE001 - fall back to repr for exotic values
        return repr(value)
    return text


def _client_fs_flags(
    caps: Any,
) -> tuple[bool, bool]:
    """Extract ``(reads_files, writes_files)`` from client capabilities."""
    if caps is None:
        return False, False
    fs = caps.get("fs") if isinstance(caps, Mapping) else getattr(caps, "fs", None)
    if fs is None:
        return False, False

    def flag(*names: str) -> bool:
        for name in names:
            if isinstance(fs, Mapping):
                if fs.get(name):
                    return True
            elif getattr(fs, name, None):
                return True
        return False

    return flag("read_text_file", "readTextFile"), flag(
        "write_text_file", "writeTextFile"
    )


def _require_same_cwd(session: Session, cwd: str) -> None:
    """ACP requires an existing session's cwd to match on resume/load."""
    requested = str(Path(cwd).resolve())
    if session.cwd != requested:
        log.warning(
            "session %s cwd mismatch: session=%s requested=%s",
            session.session_id,
            session.cwd,
            requested,
        )
        raise RequestError.invalid_params(
            {
                "sessionId": session.session_id,
                "cwd": requested,
                "sessionCwd": session.cwd,
            }
        )


class AcpAgent(Agent):
    """Agent Client Protocol server bridging prompts to ``harness.invoke``."""

    def __init__(
        self,
        *,
        catalog: list[str] | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        environ = os.environ if env is None else env
        self._catalog = list(catalog) if catalog is not None else load_model_catalog(environ)
        if not self._catalog:
            raise RuntimeError("model catalog must not be empty")
        self._default_max_steps = parse_max_steps(environ)
        self._recursion_enabled = parse_recursion(environ)
        self._exec_timeout = parse_exec_timeout(environ)

        self._conn: Any = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._client_caps: Any = None
        self._sessions: dict[str, Session] = {}
        # Prior turns survive a process restart so ``session/resume`` can
        # rehydrate the conversation in T3.
        self._history_store = SessionHistoryStore(environ.get(SESSION_DIR_ENV))
        self._log_dir = environ.get(LOG_DIR_ENV)
        # One shell choice for the process (Git Bash / PowerShell / cmd / sh).
        self._shell = find_shell(environ)

        # ``invoke`` needs a process-wide base config even though every prompt
        # passes a ConfigOverride with the session model.
        configure(
            model=self._catalog[0],
            max_steps=self._default_max_steps,
            recursion_enabled=self._recursion_enabled,
            exec_timeout=self._exec_timeout,
        )

    # -- connection ---------------------------------------------------------
    def on_connect(self, conn: Any) -> None:
        self._conn = conn
        try:
            self._loop = asyncio.get_running_loop()
        except RuntimeError:  # pragma: no cover - on_connect runs inside the loop
            self._loop = None

    # -- protocol: initialize ----------------------------------------------
    async def initialize(
        self,
        protocol_version: int,
        client_capabilities: Any = None,
        client_info: Any = None,
        **kwargs: Any,
    ) -> InitializeResponse:
        self._client_caps = client_capabilities
        return InitializeResponse(
            protocol_version=PROTOCOL_VERSION,
            agent_capabilities=AgentCapabilities(
                # loadSession stays false: T3 reopens threads via session/resume.
                # session/load is implemented (replays user/final text) but not
                # advertised because T3's load path expects replay-idle
                # semantics and our history only stores user + final answer.
                load_session=False,
                prompt_capabilities=PromptCapabilities(
                    image=True,
                    audio=False,
                    embedded_context=True,
                ),
                session_capabilities=SessionCapabilities(
                    close=SessionCloseCapabilities(),
                    resume=SessionResumeCapabilities(),
                ),
            ),
            auth_methods=[],
            agent_info=Implementation(
                name="harness",
                title="Harness",
                version=harness.__version__,
            ),
        )

    # -- protocol: sessions -------------------------------------------------
    async def new_session(
        self,
        cwd: str,
        additional_directories: list[str] | None = None,
        mcp_servers: list[Any] | None = None,
        system_prompt: Any = None,
        config_options: list[Any] | None = None,
        **kwargs: Any,
    ) -> NewSessionResponse:
        session = await self._create_session(
            new_session_id(), cwd, config_options, mcp_servers
        )
        log.info("created session %s (cwd=%s)", session.session_id, session.cwd)
        return NewSessionResponse(
            session_id=session.session_id,
            config_options=build_config_options(session),
        )

    async def resume_session(
        self,
        session_id: str,
        cwd: str,
        additional_directories: list[str] | None = None,
        mcp_servers: list[Any] | None = None,
        system_prompt: Any = None,
        config_options: list[Any] | None = None,
        **kwargs: Any,
    ) -> ResumeSessionResponse:
        """Re-attach to a session after a server restart (T3 reopen/restart).

        The agent process is new, so the session map is empty and the client
        passes the previous id: rebuild it with that exact id and load the
        persisted conversation history. An already-live session is returned
        as-is (no MCP reconnect), but only when the cwd matches — ACP requires
        the resumed session to keep its workspace.
        """
        session = self._sessions.get(session_id)
        if session is None:
            session = await self._create_session(
                session_id, cwd, config_options, mcp_servers, load_history=True
            )
            log.info(
                "resumed session %s (cwd=%s, %d prior turn(s))",
                session_id,
                session.cwd,
                len(session.history),
            )
        else:
            _require_same_cwd(session, cwd)
        return ResumeSessionResponse(config_options=build_config_options(session))

    async def load_session(
        self,
        session_id: str,
        cwd: str,
        additional_directories: list[str] | None = None,
        mcp_servers: list[Any] | None = None,
        system_prompt: Any = None,
        config_options: list[Any] | None = None,
        **kwargs: Any,
    ) -> LoadSessionResponse:
        """Rebuild a session and replay prior turns as ``session/update``s.

        Implemented but not advertised (``loadSession=false``): T3 reopens
        threads with ``session/resume``, and replay-idle semantics would need
        the full turn transcript (we persist user + final answer text only).
        """
        session = self._sessions.get(session_id)
        if session is None:
            session = await self._create_session(
                session_id, cwd, config_options, mcp_servers, load_history=True
            )
        else:
            _require_same_cwd(session, cwd)
        await self._replay_history(session)
        return LoadSessionResponse(config_options=build_config_options(session))

    async def _replay_history(self, session: Session) -> None:
        assert self._conn is not None
        for index, turn in enumerate(session.history):
            user = turn.get("user", "")
            assistant = turn.get("assistant", "")
            for update in (
                UserMessageChunk(
                    content=TextContentBlock(text=user),
                    message_id=f"replay-{session.session_id}-{index}-user",
                ),
                AgentMessageChunk(
                    content=TextContentBlock(text=assistant),
                    message_id=f"replay-{session.session_id}-{index}-assistant",
                ),
            ):
                try:
                    await self._conn.session_update(session.session_id, update)
                except Exception:  # noqa: BLE001 - replay is best effort
                    log.warning("failed to replay history", exc_info=True)
                    return

    async def _create_session(
        self,
        session_id: str,
        cwd: str,
        config_options: list[Any] | None = None,
        mcp_servers: list[Any] | None = None,
        *,
        load_history: bool = False,
    ) -> Session:
        absolute_cwd = str(Path(cwd).resolve())
        reads_files, writes_files = _client_fs_flags(self._client_caps)
        session = Session(
            session_id=session_id,
            cwd=absolute_cwd,
            catalog=list(self._catalog),
            model_spec=self._catalog[0],
            max_steps=self._default_max_steps,
            recursion_enabled=self._recursion_enabled,
            exec_timeout=self._exec_timeout,
            client_reads_files=reads_files,
            client_writes_files=writes_files,
        )
        if load_history:
            session.history = self._history_store.load(session_id)
        self._sessions[session_id] = session
        apply_initial_config_options(session, config_options)

        specs, skipped = normalize_servers(mcp_servers)
        session.trace = self._start_trace(session, specs, skipped)
        if skipped:
            log.info(
                "skipping unsupported MCP servers: %s (stdio transport only)",
                ", ".join(skipped),
            )
        if specs:
            manager = McpManager(specs, cwd=absolute_cwd)
            # Assign before starting so a cancelled/disconnected session can
            # still reach the manager and stop its thread.
            session.mcp = manager
            try:
                # Connecting blocks; run it off the event loop. Never fail the
                # session on MCP errors.
                await asyncio.to_thread(manager.start)
            except BaseException:
                # Shield the cleanup so a second cancellation cannot skip it.
                try:
                    await asyncio.shield(asyncio.to_thread(manager.close))
                except BaseException:  # noqa: BLE001 - close keeps running
                    log.warning(
                        "MCP cleanup interrupted for session %s", session.session_id
                    )
                session.mcp = None
                self._sessions.pop(session.session_id, None)
                if session.trace is not None:
                    session.trace.write("error", error_type="McpStartError")
                    session.trace.close()
                    session.trace = None
                raise
            tools = manager.describe()
            if tools:
                log.info("bound %d MCP tool(s): %s", len(tools), ", ".join(tools))

        return session

    def _start_trace(
        self,
        session: Session,
        specs: list[Any],
        skipped: list[str],
    ) -> SessionTrace | None:
        """Create the per-session JSONL trace and log its path."""
        try:
            trace = SessionTrace(session.session_id, log_dir=self._log_dir)
        except Exception:  # noqa: BLE001 - tracing must never block a session
            log.warning("could not create session trace", exc_info=True)
            return None
        trace.write(
            "session_new",
            cwd=session.cwd,
            model=session.model_spec,
            catalog=list(session.catalog),
            max_steps=session.max_steps,
            recursion=session.recursion_enabled,
            exec_timeout=session.exec_timeout,
            client_fs={
                "read": session.client_reads_files,
                "write": session.client_writes_files,
            },
            shell=self._shell.label,
            # Names/commands/args only: MCP env values are credentials.
            mcp_servers=[
                {
                    "name": spec.name,
                    "command": spec.command,
                    "args": list(spec.args),
                    "env_keys": sorted(spec.env),
                }
                for spec in specs
            ],
            mcp_skipped=skipped,
        )
        log.info("session trace: %s", trace.path)
        return trace

    async def close_session(self, session_id: str, **kwargs: Any) -> None:
        session = self._sessions.pop(session_id, None)
        if session is not None:
            session.cancel_event.set()
            if session.mcp is not None:
                # Joins the MCP thread (contexts close in their owning task).
                await asyncio.to_thread(session.mcp.close)
                session.mcp = None
            if session.trace is not None:
                session.trace.write("session_close")
                session.trace.close()
            log.info("closed session %s", session_id)
        return None

    async def set_config_option(
        self,
        session_id: str,
        config_id: str,
        value: str | bool,
        **kwargs: Any,
    ) -> SetSessionConfigOptionResponse:
        session = self._sessions.get(session_id)
        if session is None:
            raise RequestError.resource_not_found(session_id)

        if config_id == MODEL_CONFIG_ID:
            if not isinstance(value, str) or value not in session.catalog:
                raise RequestError.invalid_params(
                    {
                        "configId": config_id,
                        "value": value,
                        "allowed": session.catalog,
                    }
                )
            session.model_spec = value
        elif config_id == MAX_STEPS_CONFIG_ID:
            try:
                parsed = int(str(value))
            except (TypeError, ValueError):
                raise RequestError.invalid_params(
                    {"configId": config_id, "value": value}
                ) from None
            if parsed <= 0:
                raise RequestError.invalid_params(
                    {"configId": config_id, "value": value}
                )
            session.max_steps = parsed
        else:
            raise RequestError.invalid_params({"configId": config_id})

        return SetSessionConfigOptionResponse(
            config_options=build_config_options(session)
        )

    async def cancel(self, session_id: str, **kwargs: Any) -> None:
        """Set the cancel flag; the loop stops at the next step boundary.

        A model request already in flight cannot be interrupted from here — the
        harness loop only checks the flag between LLM calls and REPL executions.
        """
        session = self._sessions.get(session_id)
        if session is not None:
            session.cancel_event.set()
            if session.trace is not None:
                session.trace.write("cancel", reason="client requested")
            log.info("cancel requested for session %s", session_id)

    # -- protocol: prompt ---------------------------------------------------
    async def prompt(
        self,
        session_id: str,
        prompt: list[Any],
        **kwargs: Any,
    ) -> PromptResponse:
        session = self._sessions.get(session_id)
        if session is None:
            raise RequestError.resource_not_found(session_id)

        # Pulling images off disk / decoding base64 is blocking I/O; keep it off
        # the event loop so a large attachment can't stall the ACP connection.
        # A malformed prompt must degrade to "no images", never fail the turn.
        try:
            extraction = await asyncio.to_thread(
                extract_images_detailed, prompt, session.cwd
            )
        except Exception:  # noqa: BLE001 - extraction must never break a prompt
            log.warning("image extraction failed; continuing without images",
                        exc_info=True)
            extraction = ImageExtraction()
        task_text = build_task(prompt, extraction)
        images = extraction.images
        if session.trace is not None:
            session.trace.write(
                "prompt",
                task=task_text,
                blocks=describe_blocks(prompt),
                images=[
                    {"mime_type": image.mime_type, "bytes": len(image.data)}
                    for image in images
                ],
                images_skipped=extraction.skipped_count,
                images_dropped=extraction.drop_reasons,
                history_turns=len(session.history),
                model=session.model_spec,
                max_steps=session.max_steps,
            )
        async with session.lock:
            # Fresh event per turn: a cancel that arrived while this prompt was
            # queued must not leak into it, and a cancel for *this* turn still
            # works because emitter/hooks/MCP bind to the event below.
            session.cancel_event = threading.Event()
            return await self._run_prompt(session, task_text, images)

    async def _run_prompt(
        self,
        session: Session,
        task_text: str,
        images: list[Any] | None = None,
    ) -> PromptResponse:
        assert self._conn is not None, "ACP connection is not initialized"
        assert self._loop is not None, "event loop is not available"

        emitter = SessionEmitter(
            self._loop,
            self._conn,
            session.session_id,
            cancel_event=session.cancel_event,
        )
        toolbox = Toolbox(session, emitter, shell=self._shell)
        update_hook = AcpUpdateHook(emitter)
        cancel_hook = CancelHook(session.cancel_event)
        trace_hook = TraceHook(session.trace, model=session.model_spec) if session.trace else None

        # Tools available to this turn. Scoped so recursive ``invoke`` calls
        # inherit them (they rebuild inputs from the scope, not the caller).
        tool_inputs: dict[str, Any] = {
            "cwd": session.cwd,
            "read_file": toolbox.read_file,
            "write_file": toolbox.write_file,
            "list_dir": toolbox.list_dir,
            "run_command": toolbox.run_command,
        }
        inputs: dict[str, Any] = {"task": task_text, **tool_inputs}
        if session.history:
            inputs["conversation_history"] = [dict(entry) for entry in session.history]

        mcp_names: list[str] = []
        if session.mcp is not None:
            bound = session.mcp.bind(
                emitter, session.cancel_event, trace=session.trace
            )
            for name, fn in bound.items():
                if name in tool_inputs:
                    # Built-ins win; never silently shadow read_file & friends.
                    log.warning(
                        "MCP tool %r collides with a built-in variable; skipping it",
                        name,
                    )
                    continue
                tool_inputs[name] = fn
                inputs[name] = fn
                mcp_names.append(name)

        override = ConfigOverride(
            model=session.model(),
            protocol=AcpProtocol(
                mcp_tools=tuple(mcp_names), shell=self._shell.label
            ),
            max_steps=session.max_steps,
            recursion_enabled=session.recursion_enabled,
            exec_timeout=session.exec_timeout,
        )

        def run_invoke() -> Any:
            # Scoped hooks/tools (not positional ones) so recursive ``invoke``
            # calls rebuild from them and keep streaming updates, cancellation
            # and the workspace tools. The override is entered as a context
            # manager for the same reason. cancel_hook comes first so a
            # cancelled turn suppresses the traceback update from update_hook.
            hooks = (
                [trace_hook, cancel_hook, update_hook]
                if trace_hook is not None
                else [cancel_hook, update_hook]
            )
            with scope(**tool_inputs), override, push_scoped_hooks(*hooks):
                return invoke(return_result=True, images=images, **inputs)

        try:
            result = await asyncio.to_thread(run_invoke)
        except InvokeCancelled:
            log.info("prompt cancelled for session %s", session.session_id)
            if session.trace is not None:
                session.trace.write("final", stop_reason="cancelled")
            return PromptResponse(stop_reason="cancelled")
        except RuntimeError as exc:
            if "exceeded max_steps" in str(exc):
                await self._send_text(
                    session.session_id,
                    f"Reached the {session.max_steps}-step limit before the task "
                    "returned a value.",
                )
                if session.trace is not None:
                    session.trace.write(
                        "final", stop_reason="max_turn_requests", error=str(exc)
                    )
                return PromptResponse(stop_reason="max_turn_requests")
            await self._report_error(session.session_id, exc)
            return PromptResponse(stop_reason="end_turn")
        except Exception as exc:  # noqa: BLE001 - surface all failures to the client
            await self._report_error(session.session_id, exc)
            return PromptResponse(stop_reason="end_turn")

        final_text = render_value(result.value)
        if len(final_text) > MAX_FINAL_CHARS:
            final_text = final_text[:MAX_FINAL_CHARS] + "\n… [truncated]"
        await self._send_text(session.session_id, final_text)
        session.history.append({"user": task_text, "assistant": final_text})
        del session.history[:-HISTORY_MAX_TURNS]
        self._history_store.save(session.session_id, session.history)
        if session.trace is not None:
            trajectory = result.trajectory
            session.trace.write(
                "final",
                stop_reason="end_turn",
                value=final_text,
                tokens=trajectory.total_tokens,
                cost_usd=trajectory.total_cost_usd,
                trajectory=trajectory.to_dict(),
            )
        return PromptResponse(stop_reason="end_turn")

    # -- helpers ------------------------------------------------------------
    async def _send_text(self, session_id: str, text: str) -> None:
        assert self._conn is not None
        message = AgentMessageChunk(
            content=TextContentBlock(text=text),
            message_id=f"msg_{uuid.uuid4().hex[:12]}",
        )
        try:
            await self._conn.session_update(session_id, message)
        except Exception:  # noqa: BLE001 - never fail a prompt on a lost update
            log.warning("failed to send ACP message", exc_info=True)

    async def _report_error(self, session_id: str, exc: BaseException) -> None:
        formatted = "".join(
            traceback.format_exception(type(exc), exc, exc.__traceback__)
        )
        log.error("harness prompt failed: %s", formatted)
        session = self._sessions.get(session_id)
        if session is not None and session.trace is not None:
            session.trace.write(
                "error",
                error_type=type(exc).__name__,
                message=str(exc),
                traceback=formatted,
            )
            session.trace.write("final", stop_reason="end_turn", error=str(exc))
        detail = f"{type(exc).__name__}: {exc}"
        if len(detail) > MAX_FINAL_CHARS:
            detail = detail[:MAX_FINAL_CHARS] + "… [truncated]"
        await self._send_text(session_id, f"**Harness error:** {detail}")

    # -- protocol: extensions ----------------------------------------------
    async def ext_method(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        raise RequestError.method_not_found(method)

    async def ext_notification(self, method: str, params: dict[str, Any]) -> None:
        return None
