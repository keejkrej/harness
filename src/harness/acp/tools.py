"""Synchronous REPL tools that emit ACP tool calls and request permission.

The harness REPL exposes every ``invoke`` input as a Python variable, so these
bound methods are passed in as ``read_file``, ``write_file``, ``list_dir`` and
``run_command``. Docstrings matter: ``harness.describe`` shows the signature and
first docstring line to the model.
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

from acp.schema import (
    ContentToolCallContent,
    PermissionOption,
    TextContentBlock,
    ToolCallLocation,
    ToolCallProgress,
    ToolCallStart,
    ToolCallUpdate,
)

from harness.acp.emitter import SessionEmitter
from harness.acp.errors import InvokeCancelled
from harness.acp.session import Session

MAX_TOOL_TEXT = 20_000
COMMAND_POLL_INTERVAL = 0.1
KILL_WAIT = 1.0
TASKKILL_TIMEOUT = 2.0

ALLOW_ONCE = PermissionOption(option_id="allow_once", name="Allow once", kind="allow_once")
REJECT = PermissionOption(option_id="reject", name="Reject", kind="reject_once")
PERMISSION_OPTIONS: list[PermissionOption] = [ALLOW_ONCE, REJECT]


def venv_bin_dir(base: Path) -> Path | None:
    """The project virtualenv's bin/Scripts directory, if present."""
    scripts = base / ".venv" / ("Scripts" if os.name == "nt" else "bin")
    return scripts if scripts.is_dir() else None


def child_env(base: Path) -> dict[str, str]:
    """Environment for child processes, preferring the project virtualenv.

    Prepending ``<cwd>/.venv/Scripts`` makes bare ``python``/``pytest`` resolve
    to the project interpreter instead of a Windows Store stub, while keeping
    the rest of the parent environment intact.
    """
    env = dict(os.environ)
    bin_dir = venv_bin_dir(base)
    if bin_dir is not None:
        env["PATH"] = str(bin_dir) + os.pathsep + env.get("PATH", "")
        env["VIRTUAL_ENV"] = str(bin_dir.parent)
    return env


def _kill_tree(proc: subprocess.Popen[bytes]) -> None:
    """Kill the process and its children (best effort, never raises)."""
    if proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=TASKKILL_TIMEOUT,
            )
        else:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except Exception:  # noqa: BLE001 - fall back to killing the direct child
        with contextlib.suppress(Exception):
            proc.kill()


def _read_temp(handle: Any) -> str:
    """Read a temp file the child wrote to, without waiting for pipe EOF."""
    try:
        handle.flush()
        handle.seek(0)
        data = handle.read()
    except (OSError, ValueError):  # pragma: no cover - closed/vanished file
        return ""
    if isinstance(data, bytes):
        return data.decode("utf-8", errors="replace")
    return data


def _truncate(text: str, limit: int = MAX_TOOL_TEXT) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n… [truncated, {len(text)} chars total]"


def _new_call_id() -> str:
    return f"tool_{uuid.uuid4().hex[:12]}"


def _outcome_parts(response: Any) -> tuple[str | None, str | None]:
    """Return ``(outcome, option_id)`` from a permission response (model or dict)."""
    if response is None:
        return None, None
    outcome = response.get("outcome") if isinstance(response, dict) else getattr(
        response, "outcome", None
    )
    if isinstance(outcome, dict):
        option_id = outcome.get("optionId") or outcome.get("option_id")
        return outcome.get("outcome"), option_id
    return getattr(outcome, "outcome", None), getattr(outcome, "option_id", None)


class Toolbox:
    """Workspace-scoped tools bound to one ACP session."""

    def __init__(self, session: Session, emitter: SessionEmitter) -> None:
        self._session = session
        self._emitter = emitter
        self._cwd = Path(session.cwd).resolve()

    # -- path safety --------------------------------------------------------
    def _resolve(self, path: str | None) -> Path:
        raw = Path(path or ".")
        candidate = raw if raw.is_absolute() else self._cwd / raw
        resolved = candidate.resolve()
        if resolved != self._cwd and self._cwd not in resolved.parents:
            raise PermissionError(
                f"path {path!r} is outside the session workspace {self._cwd}"
            )
        return resolved

    def _relative(self, target: Path) -> str:
        try:
            return target.relative_to(self._cwd).as_posix()
        except ValueError:
            return str(target)

    # -- ACP helpers --------------------------------------------------------
    def _start(
        self,
        call_id: str,
        *,
        kind: str,
        name: str,
        title: str,
        target: Path,
        raw_input: dict[str, Any] | None = None,
    ) -> None:
        self._emitter.update(
            ToolCallStart(
                tool_call_id=call_id,
                kind=kind,  # type: ignore[arg-type]
                name=name,
                title=title,
                status="in_progress",
                locations=[ToolCallLocation(path=str(target))],
                raw_input=raw_input,
            )
        )

    def _finish(
        self,
        call_id: str,
        *,
        status: str,
        text: str,
        raw_output: Any = None,
    ) -> None:
        self._emitter.update(
            ToolCallProgress(
                tool_call_id=call_id,
                status=status,  # type: ignore[arg-type]
                content=[
                    ContentToolCallContent(
                        content=TextContentBlock(text=_truncate(text))
                    )
                ],
                raw_output=raw_output,
            )
        )

    def _require_permission(self, update: ToolCallUpdate) -> None:
        response = self._emitter.request_permission(update, PERMISSION_OPTIONS)
        outcome, option_id = _outcome_parts(response)
        if outcome == "cancelled":
            # Stop the whole turn: the REPL turns exceptions into observations,
            # so set the session flag for CancelHook to observe as well.
            self._session.cancel_event.set()
            raise InvokeCancelled("permission request cancelled by client")
        if outcome != "selected":
            raise PermissionError(
                f"User denied {update.title or 'the requested operation'}"
            )
        if option_id != ALLOW_ONCE.option_id:
            raise PermissionError(
                f"User denied {update.title or 'the requested operation'}"
            )

    # -- fs access ----------------------------------------------------------
    def _read_text(self, target: Path) -> str:
        if self._session.client_reads_files:
            return self._emitter.read_text_file(str(target))
        return target.read_text(encoding="utf-8")

    def _write_text(self, target: Path, content: str) -> None:
        if self._session.client_writes_files:
            self._emitter.write_text_file(str(target), content)
            return
        target.write_text(content, encoding="utf-8")

    # -- tools --------------------------------------------------------------
    def read_file(self, path: str) -> str:
        """Read a UTF-8 text file inside the workspace and return its contents."""
        target = self._resolve(path)
        rel = self._relative(target)
        call_id = _new_call_id()
        self._start(
            call_id,
            kind="read",
            name="read_file",
            title=f"Read {rel}",
            target=target,
            raw_input={"path": path},
        )
        try:
            content = self._read_text(target)
        except Exception as exc:
            self._finish(
                call_id,
                status="failed",
                text=f"Failed to read {rel}: {type(exc).__name__}: {exc}",
            )
            raise
        preview = _truncate(content)
        self._finish(call_id, status="completed", text=preview, raw_output=preview)
        return content

    def write_file(self, path: str, content: str) -> str:
        """Write text to a file inside the workspace (creates parent dirs)."""
        target = self._resolve(path)
        rel = self._relative(target)
        call_id = _new_call_id()
        self._start(
            call_id,
            kind="edit",
            name="write_file",
            title=f"Write {rel}",
            target=target,
            raw_input={"path": path, "content": content},
        )
        try:
            self._require_permission(
                ToolCallUpdate(
                    tool_call_id=call_id,
                    kind="edit",
                    name="write_file",
                    title=f"Write {rel}",
                    locations=[ToolCallLocation(path=str(target))],
                    raw_input={"path": path, "content": content},
                )
            )
            target.parent.mkdir(parents=True, exist_ok=True)
            self._write_text(target, content)
        except Exception as exc:
            self._finish(
                call_id,
                status="failed",
                text=f"Failed to write {rel}: {type(exc).__name__}: {exc}",
            )
            raise
        self._finish(
            call_id,
            status="completed",
            text=f"Wrote {len(content)} chars to {rel}",
            raw_output={"path": str(target), "chars": len(content)},
        )
        return f"Wrote {len(content)} chars to {rel}"

    def list_dir(self, path: str = ".") -> list[str]:
        """List a directory inside the workspace (directory names end with '/')."""
        target = self._resolve(path)
        rel = self._relative(target)
        call_id = _new_call_id()
        self._start(
            call_id,
            kind="read",
            name="list_dir",
            title=f"List {rel}",
            target=target,
            raw_input={"path": path},
        )
        try:
            entries = sorted(
                f"{entry.name}/" if entry.is_dir() else entry.name
                for entry in target.iterdir()
            )
        except Exception as exc:
            self._finish(
                call_id,
                status="failed",
                text=f"Failed to list {rel}: {type(exc).__name__}: {exc}",
            )
            raise
        self._finish(
            call_id,
            status="completed",
            text="\n".join(entries) if entries else "(empty directory)",
            raw_output=entries,
        )
        return entries

    def run_command(
        self, command: str, cwd: str | None = None, timeout: int = 120
    ) -> dict[str, Any]:
        """Run a non-interactive shell command in the workspace; returns exit_code/stdout/stderr."""
        target = self._resolve(cwd or ".")
        rel = self._relative(target)
        call_id = _new_call_id()
        title = command if len(command) <= 80 else command[:77] + "..."
        self._start(
            call_id,
            kind="execute",
            name="run_command",
            title=f"Run {title}",
            target=target,
            raw_input={"command": command, "cwd": rel},
        )
        try:
            self._require_permission(
                ToolCallUpdate(
                    tool_call_id=call_id,
                    kind="execute",
                    name="run_command",
                    title=f"Run {title}",
                    locations=[ToolCallLocation(path=str(target))],
                    raw_input={"command": command, "cwd": rel},
                )
            )
            completed = self._run_process(command, target, timeout)
        except Exception as exc:
            self._finish(
                call_id,
                status="failed",
                text=f"Command failed: {type(exc).__name__}: {exc}",
            )
            raise

        stdout = _truncate(completed.stdout or "")
        stderr = _truncate(completed.stderr or "")
        status = "completed" if completed.returncode == 0 else "failed"
        body = f"exit code {completed.returncode}"
        if stdout:
            body += f"\nstdout:\n{stdout}"
        if stderr:
            body += f"\nstderr:\n{stderr}"
        self._finish(
            call_id,
            status=status,
            text=body,
            raw_output={
                "exit_code": completed.returncode,
                "stdout": stdout,
                "stderr": stderr,
            },
        )
        return {
            "exit_code": completed.returncode,
            "stdout": stdout,
            "stderr": stderr,
        }

    def _run_process(
        self, command: str, target: Path, timeout: float
    ) -> subprocess.CompletedProcess[str]:
        """Run ``command`` with a closed stdin so it can never eat ACP traffic.

        Output goes to temp files (not pipes): the *main* process exiting ends
        the call, so a background grandchild holding stdout cannot stall the
        tool. Polls ``proc.poll()`` so ``session/cancel`` aborts promptly, and
        kills the process tree on cancel/timeout.
        """
        kwargs: dict[str, Any] = {}
        if os.name == "nt":
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            kwargs["start_new_session"] = True
        out_file = tempfile.TemporaryFile()
        err_file = tempfile.TemporaryFile()
        try:
            proc = subprocess.Popen(
                command,
                shell=True,
                cwd=str(target),
                stdin=subprocess.DEVNULL,
                stdout=out_file,
                stderr=err_file,
                text=False,
                env=child_env(target),
                **kwargs,
            )
            deadline = time.monotonic() + max(1.0, float(timeout))
            canceled = False
            timed_out = False
            try:
                while proc.poll() is None:
                    if self._session.cancel_event.is_set():
                        canceled = True
                        _kill_tree(proc)
                        break
                    if time.monotonic() >= deadline:
                        timed_out = True
                        _kill_tree(proc)
                        break
                    time.sleep(COMMAND_POLL_INTERVAL)
            finally:
                if proc.poll() is None:  # pragma: no cover - defensive
                    _kill_tree(proc)
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=KILL_WAIT)

            stdout = _read_temp(out_file)
            stderr = _read_temp(err_file)
            if canceled:
                raise InvokeCancelled("command cancelled by client")
            if timed_out:
                raise TimeoutError(f"command exceeded {timeout}s")
            return subprocess.CompletedProcess(
                command, proc.returncode, stdout, stderr
            )
        finally:
            # A background child may still hold the handle on Windows; the OS
            # deletes the temp file once every handle is closed.
            with contextlib.suppress(OSError):
                out_file.close()
            with contextlib.suppress(OSError):
                err_file.close()
