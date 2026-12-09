"""End-to-end ACP stdio tests: spawn ``python -m harness.acp`` and talk JSON-RPC."""

from __future__ import annotations

import asyncio
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
ECHO_SERVER = FIXTURES_DIR / "mcp_echo_server.py"
TIMEOUT = 30.0
CANCEL_TIMEOUT = 10.0


def echo_mcp_entry() -> dict[str, Any]:
    """A real stdio MCP server (tests/fixtures/mcp_echo_server.py)."""
    return {
        "name": "echo",
        "command": sys.executable,
        "args": [str(ECHO_SERVER)],
        "env": [],
    }


class AcpClient:
    """Minimal newline-delimited JSON-RPC client that also answers agent requests."""

    def __init__(
        self,
        *,
        script: list[str],
        models: str | None = None,
        extra_env: dict[str, str] | None = None,
    ) -> None:
        env = dict(os.environ)
        env["HARNESS_MODEL"] = "scripted"
        env["HARNESS_SCRIPT"] = json.dumps(script)
        if models is not None:
            env["HARNESS_MODELS"] = models
        if extra_env:
            env.update(extra_env)
        if "HARNESS_SESSION_DIR" not in (extra_env or {}):
            # Keep persisted history out of the real ~/.harness during tests.
            env["HARNESS_SESSION_DIR"] = tempfile.mkdtemp(
                prefix="harness-sessions-"
            )
        if "HARNESS_LOG_DIR" not in (extra_env or {}):
            # Same for JSONL traces.
            env["HARNESS_LOG_DIR"] = tempfile.mkdtemp(prefix="harness-logs-")
        existing = env.get("PYTHONPATH")
        env["PYTHONPATH"] = (
            f"{SRC_DIR}{os.pathsep}{existing}" if existing else str(SRC_DIR)
        )

        self._proc = subprocess.Popen(
            [sys.executable, "-m", "harness.acp"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            cwd=str(REPO_ROOT),
        )
        self._messages: queue.Queue[dict[str, Any]] = queue.Queue()
        self._send_lock = threading.Lock()
        self._next_id = 0
        self.notifications: list[dict[str, Any]] = []
        self.agent_requests: list[dict[str, Any]] = []
        self.stderr_lines: list[str] = []
        self.unparsed: list[str] = []
        self.auto_answer_permissions = True
        self.permission_answer: dict[str, Any] = {
            "outcome": {"outcome": "selected", "optionId": "allow_once"}
        }
        self._reader = threading.Thread(target=self._read_stdout, daemon=True)
        self._reader.start()
        self._stderr_reader = threading.Thread(target=self._read_stderr, daemon=True)
        self._stderr_reader.start()

    # -- transport ----------------------------------------------------------
    def _read_stdout(self) -> None:
        assert self._proc.stdout is not None
        for line in self._proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                self._messages.put(json.loads(line))
            except json.JSONDecodeError:
                self._messages.put({"__unparsed__": line})

    def _read_stderr(self) -> None:
        assert self._proc.stderr is not None
        for line in self._proc.stderr:
            self.stderr_lines.append(line.rstrip())

    def _send(self, payload: dict[str, Any]) -> None:
        assert self._proc.stdin is not None
        with self._send_lock:
            self._proc.stdin.write(json.dumps(payload) + "\n")
            self._proc.stdin.flush()

    def request(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        timeout: float = TIMEOUT,
    ) -> Any:
        message = self.call(method, params, timeout=timeout)
        if "error" in message:
            raise AssertionError(f"JSON-RPC error: {message['error']}")
        return message.get("result")

    def request_error(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        timeout: float = TIMEOUT,
    ) -> dict[str, Any]:
        """Send a request and return its JSON-RPC error object."""
        message = self.call(method, params, timeout=timeout)
        if "error" not in message:
            raise AssertionError(f"expected a JSON-RPC error, got: {message}")
        return message["error"]

    def call(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        timeout: float = TIMEOUT,
    ) -> dict[str, Any]:
        """Send a request and return the raw JSON-RPC response message."""
        if params is None:
            params = {}
        request_id = self._next_id
        self._next_id += 1
        self._send(
            {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}
        )
        return self._wait_for_response(request_id, timeout=timeout)

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        self._send({"jsonrpc": "2.0", "method": method, "params": params or {}})

    def _wait_for_response(
        self, request_id: int, timeout: float = TIMEOUT
    ) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AssertionError(
                    f"timed out waiting for response {request_id}; "
                    f"stderr={self.stderr_lines[-20:]}"
                )
            try:
                message = self._messages.get(timeout=min(remaining, 0.2))
            except queue.Empty:
                if self._proc.poll() is not None:
                    raise AssertionError(
                        f"agent exited with {self._proc.returncode}; "
                        f"stderr={self.stderr_lines[-20:]}"
                    ) from None
                continue

            if "__unparsed__" in message:
                self.unparsed.append(message["__unparsed__"])
                raise AssertionError(
                    f"non-JSON output on stdout: {message['__unparsed__']!r}"
                )

            if "method" in message:
                if "id" in message:
                    self.agent_requests.append(message)
                    self._answer_agent_request(message)
                else:
                    self.notifications.append(message)
                continue

            if message.get("id") != request_id:
                continue
            return message

    def _answer_agent_request(self, message: dict[str, Any]) -> None:
        method = message.get("method")
        if method == "session/request_permission":
            if not self.auto_answer_permissions:
                return
            self._send(
                {
                    "jsonrpc": "2.0",
                    "id": message["id"],
                    "result": self.permission_answer,
                }
            )
            return
        self._send(
            {
                "jsonrpc": "2.0",
                "id": message["id"],
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }
        )

    # -- helpers ------------------------------------------------------------
    def wait_for_agent_request(
        self, method: str, timeout: float = TIMEOUT
    ) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            for request in list(self.agent_requests):
                if request.get("method") == method:
                    return request
            if self._proc.poll() is not None:
                raise AssertionError(
                    f"agent exited with {self._proc.returncode}; "
                    f"stderr={self.stderr_lines[-20:]}"
                )
            time.sleep(0.05)
        raise AssertionError(
            f"no {method} request within {timeout}s; "
            f"seen={[r.get('method') for r in self.agent_requests]}"
        )

    def wait_for_update(
        self,
        kind: str,
        name: str | None = None,
        timeout: float = TIMEOUT,
    ) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            for update in self.updates(kind):
                if name is None or update.get("name") == name:
                    return update
            if self._proc.poll() is not None:
                raise AssertionError(
                    f"agent exited with {self._proc.returncode}; "
                    f"stderr={self.stderr_lines[-20:]}"
                )
            time.sleep(0.05)
        raise AssertionError(
            f"no {kind} update for {name!r} within {timeout}s; "
            f"kinds={self.all_update_kinds()}"
        )

    def permission_requests(self) -> list[dict[str, Any]]:
        return [
            request
            for request in self.agent_requests
            if request.get("method") == "session/request_permission"
        ]

    def update_texts(self, kind: str = "agent_message_chunk") -> list[str]:
        texts: list[str] = []
        for note in self.notifications:
            if note.get("method") != "session/update":
                continue
            update = (note.get("params") or {}).get("update") or {}
            if update.get("sessionUpdate") != kind:
                continue
            content = update.get("content") or {}
            if isinstance(content.get("text"), str):
                texts.append(content["text"])
        return texts

    def all_update_kinds(self) -> list[str]:
        kinds: list[str] = []
        for note in self.notifications:
            if note.get("method") != "session/update":
                continue
            update = (note.get("params") or {}).get("update") or {}
            kinds.append(update.get("sessionUpdate") or "")
        return kinds

    def updates(self, kind: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for note in self.notifications:
            if note.get("method") != "session/update":
                continue
            update = (note.get("params") or {}).get("update") or {}
            if update.get("sessionUpdate") == kind:
                out.append(update)
        return out

    def close(self) -> None:
        if self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:  # pragma: no cover
                self._proc.kill()
                self._proc.wait(timeout=10)
        for stream in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:  # pragma: no cover
                    pass
        # Catch stray non-JSON stdout that arrived after the last response.
        while True:
            try:
                message = self._messages.get_nowait()
            except queue.Empty:
                break
            if "__unparsed__" in message:
                self.unparsed.append(message["__unparsed__"])
        assert not self.unparsed, f"non-JSON stdout: {self.unparsed}"


@pytest.fixture()
def make_client():
    clients: list[AcpClient] = []

    def factory(
        *,
        script: list[str],
        models: str | None = None,
        extra_env: dict[str, str] | None = None,
    ) -> AcpClient:
        client = AcpClient(script=script, models=models, extra_env=extra_env)
        clients.append(client)
        client.request(
            "initialize",
            {
                "protocolVersion": 1,
                "clientCapabilities": {
                    "fs": {"readTextFile": False, "writeTextFile": False}
                },
                "clientInfo": {"name": "pytest", "title": "pytest", "version": "0"},
            },
        )
        return client

    yield factory

    for client in clients:
        client.close()


def test_initialize_new_session_and_prompt(make_client, tmp_path):
    client = make_client(script=["return 42"])

    init = client.request(
        "initialize",
        {
            "protocolVersion": 1,
            "clientCapabilities": {"fs": {}},
            "clientInfo": {"name": "pytest", "title": "pytest", "version": "0"},
        },
    )
    assert init["protocolVersion"] == 1
    assert init["agentInfo"]["name"] == "harness"

    session = client.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})
    assert session["sessionId"].startswith("sess_")
    model_option = next(
        option for option in session["configOptions"] if option["id"] == "model"
    )
    assert model_option["category"] == "model"
    assert model_option["currentValue"] == "scripted"

    result = client.request(
        "session/prompt",
        {
            "sessionId": session["sessionId"],
            "prompt": [{"type": "text", "text": "give me the answer"}],
        },
    )
    assert result["stopReason"] == "end_turn"
    assert any("42" in text for text in client.update_texts()), client.notifications


def test_write_file_permission_flow(make_client, tmp_path):
    client = make_client(script=["write_file('hello.txt', 'hi')\nreturn 'done'"])
    session = client.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})
    session_id = session["sessionId"]

    result = client.request(
        "session/prompt",
        {
            "sessionId": session_id,
            "prompt": [{"type": "text", "text": "write hello"}],
        },
    )

    assert result["stopReason"] == "end_turn"
    assert len(client.permission_requests()) == 1, client.agent_requests
    target = tmp_path / "hello.txt"
    assert target.exists()
    assert target.read_text(encoding="utf-8") == "hi"


def test_cancelled_permission_cancels_turn(make_client, tmp_path):
    client = make_client(script=["write_file('x.txt', 'hi')\nreturn 'done'"])
    client.permission_answer = {"outcome": {"outcome": "cancelled"}}
    session = client.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})

    result = client.request(
        "session/prompt",
        {
            "sessionId": session["sessionId"],
            "prompt": [{"type": "text", "text": "write x"}],
        },
    )

    assert result["stopReason"] == "cancelled"
    assert not (tmp_path / "x.txt").exists()
    assert len(client.permission_requests()) == 1, client.agent_requests
    texts = client.update_texts()
    assert not any("step limit" in text for text in texts), texts
    assert not any("InvokeCancelled" in text for text in texts), texts


def test_cancel_unblocks_pending_permission(make_client, tmp_path):
    client = make_client(script=["write_file('x.txt', 'hi')\nreturn 'done'"])
    client.auto_answer_permissions = False
    session = client.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})
    session_id = session["sessionId"]

    result: dict[str, Any] = {}

    def run_prompt() -> None:
        try:
            result["value"] = client.request(
                "session/prompt",
                {
                    "sessionId": session_id,
                    "prompt": [{"type": "text", "text": "write x"}],
                },
                timeout=CANCEL_TIMEOUT,
            )
        except BaseException as exc:  # noqa: BLE001 - surfaced below
            result["error"] = exc

    worker = threading.Thread(target=run_prompt, daemon=True)
    worker.start()
    try:
        client.wait_for_agent_request("session/request_permission")
        client.notify("session/cancel", {"sessionId": session_id})
        worker.join(timeout=CANCEL_TIMEOUT)
        assert not worker.is_alive(), "prompt did not return after session/cancel"
        assert "error" not in result, result.get("error")
        assert result["value"]["stopReason"] == "cancelled"
        assert not (tmp_path / "x.txt").exists()
    finally:
        worker.join(timeout=1.0)


def test_set_config_option_model(make_client, tmp_path):
    client = make_client(script=["return 1"], models="scripted,scripted-b")
    session = client.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})
    model_option = next(
        option for option in session["configOptions"] if option["id"] == "model"
    )
    assert [option["value"] for option in model_option["options"]] == [
        "scripted",
        "scripted-b",
    ]

    updated = client.request(
        "session/set_config_option",
        {
            "sessionId": session["sessionId"],
            "configId": "model",
            "value": "scripted-b",
        },
    )
    model_option = next(
        option for option in updated["configOptions"] if option["id"] == "model"
    )
    assert model_option["currentValue"] == "scripted-b"
    steps_option = next(
        option for option in updated["configOptions"] if option["id"] == "max_steps"
    )
    assert steps_option["currentValue"] == "30"


def test_multi_turn_history_and_resource_block(make_client, tmp_path):
    client = make_client(script=["return 1", "return 2"])
    session = client.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})
    session_id = session["sessionId"]

    first = client.request(
        "session/prompt",
        {
            "sessionId": session_id,
            "prompt": [{"type": "text", "text": "first"}],
        },
    )
    assert first["stopReason"] == "end_turn"

    second = client.request(
        "session/prompt",
        {
            "sessionId": session_id,
            "prompt": [
                {"type": "text", "text": "second"},
                {
                    "type": "resource_link",
                    "name": "notes.txt",
                    "uri": "file:///tmp/notes.txt",
                },
            ],
        },
    )
    assert second["stopReason"] == "end_turn"
    assert client.update_texts()[-1].strip() == "2"


def test_nested_invoke_streams_hooks(make_client, tmp_path):
    client = make_client(script=["return invoke(task='child')", "return 5"])
    session = client.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})

    result = client.request(
        "session/prompt",
        {
            "sessionId": session["sessionId"],
            "prompt": [{"type": "text", "text": "recurse"}],
        },
    )

    assert result["stopReason"] == "end_turn"
    assert client.update_texts()[-1].strip() == "5"
    thoughts = [
        text
        for text in client.update_texts("agent_thought_chunk")
        if not text.startswith("Model step ")
    ]
    # Exactly one *model output* thought per step (outer + nested); the
    # per-step heartbeats are filtered out so double-registered hooks still fail.
    assert len(thoughts) == 2, client.all_update_kinds()


def test_sub_invoke_inherits_workspace_tools(make_client, tmp_path):
    (tmp_path / "seed.txt").write_text("seed-content", encoding="utf-8")
    client = make_client(
        script=["return invoke(task='child')", "return read_file('seed.txt')"]
    )
    session = client.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})

    result = client.request(
        "session/prompt",
        {"sessionId": session["sessionId"], "prompt": [{"type": "text", "text": "sub"}]},
    )

    assert result["stopReason"] == "end_turn"
    assert "seed-content" in client.update_texts()[-1]
    assert not any(
        "NameError" in text or "not defined" in text
        for text in client.update_texts()
    ), client.update_texts()


def test_recursion_disabled_and_max_steps_option(make_client, tmp_path):
    client = make_client(
        script=["return invoke(task='x')"], extra_env={"HARNESS_RECURSION": "0"}
    )
    session = client.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})
    session_id = session["sessionId"]

    updated = client.request(
        "session/set_config_option",
        {"sessionId": session_id, "configId": "max_steps", "value": "10"},
    )
    steps_option = next(
        option for option in updated["configOptions"] if option["id"] == "max_steps"
    )
    assert steps_option["currentValue"] == "10"

    result = client.request(
        "session/prompt",
        {
            "sessionId": session_id,
            "prompt": [{"type": "text", "text": "recurse"}],
        },
    )
    assert result["stopReason"] == "max_turn_requests"
    assert any("NameError" in text for text in client.update_texts())


def test_max_steps_outside_presets_appears_in_options(make_client, tmp_path):
    client = make_client(
        script=["return 1"], extra_env={"HARNESS_MAX_STEPS": "45"}
    )
    session = client.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})
    steps_option = next(
        option for option in session["configOptions"] if option["id"] == "max_steps"
    )
    assert steps_option["currentValue"] == "45"
    assert "45" in [option["value"] for option in steps_option["options"]]


def test_initial_config_options_are_applied(make_client, tmp_path):
    client = make_client(script=["return 1"], models="scripted,scripted-b")
    session = client.request(
        "session/new",
        {
            "cwd": str(tmp_path),
            "mcpServers": [],
            "configOptions": [
                {"configId": "model", "value": "scripted-b"},
                {"configId": "max_steps", "value": "60"},
                {"configId": "unknown", "value": "ignored"},
            ],
        },
    )
    options = {option["id"]: option for option in session["configOptions"]}
    assert options["model"]["currentValue"] == "scripted-b"
    assert options["max_steps"]["currentValue"] == "60"


def test_normalize_servers_keeps_stdio_skips_other_transports():
    from harness.acp.mcp import normalize_servers

    specs, skipped = normalize_servers(
        [
            {"name": "echo", "command": sys.executable, "args": [], "env": []},
            {"name": "remote", "type": "http", "url": "https://example.test/mcp"},
            {"name": "sse", "type": "sse", "url": "https://example.test/sse"},
            {"name": "acp", "type": "acp", "serverId": "srv_1"},
        ]
    )
    assert [spec.name for spec in specs] == ["echo"]
    assert skipped == ["remote (http)", "sse (sse)", "acp (acp)"]


def test_mcp_tool_is_bound_and_callable(make_client, tmp_path):
    client = make_client(script=["return mcp_echo_echo(text='hi')"])
    session = client.request(
        "session/new",
        {"cwd": str(tmp_path), "mcpServers": [echo_mcp_entry()]},
    )

    result = client.request(
        "session/prompt",
        {"sessionId": session["sessionId"], "prompt": [{"type": "text", "text": "echo"}]},
    )

    assert result["stopReason"] == "end_turn"
    assert "echo:hi" in client.update_texts()[-1]
    tool_calls = client.updates("tool_call")
    call = next(c for c in tool_calls if c.get("name") == "mcp__echo__echo")
    # T3's adapter relies on this shape: rawInput server/tool plus _meta.
    assert call["rawInput"]["server"] == "echo"
    assert call["rawInput"]["tool"] == "echo"
    assert call["rawInput"]["arguments"] == {"text": "hi"}
    assert call["_meta"] == {
        "is_mcp_tool_call": True,
        "server": "echo",
        "tool": "echo",
    }
    assert any(
        update.get("status") == "completed" for update in client.updates("tool_call_update")
    )


def test_mcp_optional_arguments_are_omitted(make_client, tmp_path):
    client = make_client(
        script=["return mcp_echo_with_optional(text='hi', suffix='!')"]
    )
    session = client.request(
        "session/new",
        {"cwd": str(tmp_path), "mcpServers": [echo_mcp_entry()]},
    )

    result = client.request(
        "session/prompt",
        {"sessionId": session["sessionId"], "prompt": [{"type": "text", "text": "opt"}]},
    )

    assert result["stopReason"] == "end_turn"
    assert client.update_texts()[-1].strip() == "hi!"
    call = client.updates("tool_call")[-1]
    # ``count`` was not passed: optional None arguments are omitted entirely.
    assert call["rawInput"]["arguments"] == {"text": "hi", "suffix": "!"}


def test_mcp_tool_error_is_surfaced_as_text(make_client, tmp_path):
    client = make_client(script=["return mcp_echo_fail(message='boom')"])
    session = client.request(
        "session/new",
        {"cwd": str(tmp_path), "mcpServers": [echo_mcp_entry()]},
    )

    result = client.request(
        "session/prompt",
        {"sessionId": session["sessionId"], "prompt": [{"type": "text", "text": "fail"}]},
    )

    assert result["stopReason"] == "end_turn"
    assert "MCP error" in client.update_texts()[-1]
    assert any(
        call.get("status") == "failed" for call in client.updates("tool_call_update")
    ), client.updates("tool_call_update")


def test_broken_mcp_server_does_not_fail_session(make_client, tmp_path):
    client = make_client(script=["return 1"])
    session = client.request(
        "session/new",
        {
            "cwd": str(tmp_path),
            "mcpServers": [
                {
                    "name": "broken",
                    "command": "definitely-not-a-real-mcp-command-xyz",
                    "args": [],
                    "env": [],
                }
            ],
        },
    )
    assert session["sessionId"].startswith("sess_")

    result = client.request(
        "session/prompt",
        {"sessionId": session["sessionId"], "prompt": [{"type": "text", "text": "hi"}]},
    )
    assert result["stopReason"] == "end_turn"
    assert client.update_texts()[-1].strip() == "1"
    assert client.updates("tool_call") == []


def test_session_close_with_mcp_server(make_client, tmp_path):
    client = make_client(script=["return mcp_echo_echo(text='a')", "return 2"])
    session = client.request(
        "session/new",
        {"cwd": str(tmp_path), "mcpServers": [echo_mcp_entry()]},
    )
    first = client.request(
        "session/prompt",
        {"sessionId": session["sessionId"], "prompt": [{"type": "text", "text": "go"}]},
    )
    assert first["stopReason"] == "end_turn"

    # Closing must tear the MCP client down in its owning task (anyio scopes).
    assert client.request("session/close", {"sessionId": session["sessionId"]}) == {}

    second = client.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})
    result = client.request(
        "session/prompt",
        {"sessionId": second["sessionId"], "prompt": [{"type": "text", "text": "again"}]},
    )
    assert result["stopReason"] == "end_turn"
    assert client.update_texts()[-1].strip() == "2"
    assert not any(
        "different task" in line or "cancel scope" in line
        for line in client.stderr_lines
    ), client.stderr_lines[-20:]


def test_cancel_stops_pending_mcp_call(make_client, tmp_path):
    client = make_client(script=["return mcp_echo_slow(seconds=60)"])
    session = client.request(
        "session/new",
        {"cwd": str(tmp_path), "mcpServers": [echo_mcp_entry()]},
    )
    session_id = session["sessionId"]
    result: dict[str, Any] = {}

    def run_prompt() -> None:
        try:
            result["value"] = client.request(
                "session/prompt",
                {"sessionId": session_id, "prompt": [{"type": "text", "text": "slow"}]},
                timeout=CANCEL_TIMEOUT,
            )
        except BaseException as exc:  # noqa: BLE001 - surfaced below
            result["error"] = exc

    worker = threading.Thread(target=run_prompt, daemon=True)
    worker.start()
    try:
        client.wait_for_update("tool_call", "mcp__echo__slow")
        client.notify("session/cancel", {"sessionId": session_id})
        worker.join(timeout=CANCEL_TIMEOUT)
        assert not worker.is_alive(), "prompt did not return after session/cancel"
        assert "error" not in result, result.get("error")
        assert result["value"]["stopReason"] == "cancelled"
    finally:
        worker.join(timeout=1.0)


def test_permission_denial_stops_turn(make_client, tmp_path):
    client = make_client(script=["write_file('denied.txt', 'x')\n1", "return 'stopped'"])
    client.permission_answer = {
        "outcome": {"outcome": "selected", "optionId": "reject"}
    }
    session = client.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})

    result = client.request(
        "session/prompt",
        {"sessionId": session["sessionId"], "prompt": [{"type": "text", "text": "write"}]},
    )

    assert result["stopReason"] == "end_turn"
    assert not (tmp_path / "denied.txt").exists()
    assert "stopped" in client.update_texts()[-1]
    assert any("PermissionError" in text for text in client.update_texts())


def test_read_file_path_escape_is_blocked(make_client, tmp_path):
    outside = tmp_path.parent / "outside.txt"
    outside.write_text("secret-outside-content", encoding="utf-8")
    client = make_client(script=["read_file('../outside.txt')", "return 'blocked'"])
    session = client.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})

    result = client.request(
        "session/prompt",
        {"sessionId": session["sessionId"], "prompt": [{"type": "text", "text": "read"}]},
    )

    assert result["stopReason"] == "end_turn"
    assert client.update_texts()[-1].strip() == "blocked"
    assert not any(
        "secret-outside-content" in text for text in client.update_texts()
    ), client.update_texts()
    assert any(
        "outside the session workspace" in text for text in client.update_texts()
    )


def test_list_dir_and_run_command(make_client, tmp_path):
    (tmp_path / "seed.txt").write_text("seed", encoding="utf-8")
    client = make_client(
        script=["return list_dir('.')", "return run_command('echo hi')"]
    )
    session = client.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})
    session_id = session["sessionId"]

    listing = client.request(
        "session/prompt",
        {"sessionId": session_id, "prompt": [{"type": "text", "text": "list"}]},
    )
    assert listing["stopReason"] == "end_turn"
    entries = json.loads(client.update_texts()[-1])
    assert "seed.txt" in entries

    command = client.request(
        "session/prompt",
        {"sessionId": session_id, "prompt": [{"type": "text", "text": "run"}]},
    )
    assert command["stopReason"] == "end_turn"
    payload = json.loads(client.update_texts()[-1])
    assert payload["exit_code"] == 0
    assert "hi" in payload["stdout"]
    # run_command is permission-gated; only one prompt asked (the execute one).
    assert len(client.permission_requests()) == 1


def test_prompt_after_close_returns_resource_not_found(make_client, tmp_path):
    client = make_client(script=["return 1"])
    session = client.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})
    session_id = session["sessionId"]
    assert client.request("session/close", {"sessionId": session_id}) == {}

    error = client.request_error(
        "session/prompt",
        {"sessionId": session_id, "prompt": [{"type": "text", "text": "gone"}]},
    )
    assert error["code"] == -32002, error


def test_nested_invoke_with_exec_timeout_keeps_hooks(make_client, tmp_path):
    # Regression: timed REPL cells used to run in a ThreadPoolExecutor without
    # contextvars, so nested invoke lost the scoped ACP hooks/ConfigOverride.
    client = make_client(
        script=["return invoke(task='child')", "return 5"],
        extra_env={"HARNESS_EXEC_TIMEOUT": "10"},
    )
    session = client.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})

    result = client.request(
        "session/prompt",
        {"sessionId": session["sessionId"], "prompt": [{"type": "text", "text": "go"}]},
    )

    assert result["stopReason"] == "end_turn"
    assert client.update_texts()[-1].strip() == "5"
    thoughts = [
        text
        for text in client.update_texts("agent_thought_chunk")
        if not text.startswith("Model step ")
    ]
    assert len(thoughts) == 2, client.all_update_kinds()
    # Without context propagation the nested invoke falls back to the global
    # model and the cell reports "Unknown model: scripted".
    assert not any(
        "Execution error" in text or "Unknown model" in text
        for text in client.update_texts()
    ), client.update_texts()


def test_run_coroutine_with_cancel_maps_future_cancellation():
    import asyncio
    import concurrent.futures

    from harness.acp.emitter import run_coroutine_with_cancel
    from harness.acp.errors import InvokeCancelled

    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()

    async def raise_cancelled() -> None:
        # ``run_coroutine_threadsafe`` surfaces this as
        # ``concurrent.futures.CancelledError`` (a distinct class from
        # ``asyncio.CancelledError`` in 3.14), which must map to InvokeCancelled.
        raise concurrent.futures.CancelledError("simulated cancellation")

    try:
        with pytest.raises(InvokeCancelled):
            run_coroutine_with_cancel(
                loop, lambda: raise_cancelled(), timeout=5, label="probe"
            )
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=5)
        loop.close()


def test_resolve_command_wraps_windows_batch_shims():
    from harness.acp.mcp import _resolve_command

    command, args = _resolve_command("C:\\tools\\npx.CMD", ["--version"])
    if os.name == "nt":
        assert command.lower().endswith("cmd.exe")
        assert args[:3] == ["/d", "/s", "/c"]
        assert "npx.CMD" in args[3]
    else:
        assert command == "C:\\tools\\npx.CMD"
        assert args == ["--version"]

    exe, exe_args = _resolve_command("C:\\t3\\T3.exe", ["acp-mcp-bridge"])
    assert exe == "C:\\t3\\T3.exe"
    assert exe_args == ["acp-mcp-bridge"]


def test_mcp_bound_tool_dedupes_param_names_and_rejects_unknown_kwargs():
    import inspect

    from harness.acp.mcp import _bound_tool

    class FakeTool:
        name = "weird"
        description = "Synthetic tool."
        annotations = None
        input_schema = {
            "type": "object",
            "properties": {
                "a-b": {"type": "string"},
                "a_b": {"type": "string"},
            },
            "required": ["a-b", "a_b"],
        }

    class FakeResult:
        is_error = False
        structured_content = None
        content: list = []

    class FakeEmitter:
        def __init__(self) -> None:
            self.updates = []

        def update(self, update):
            self.updates.append(update)

    class FakeManager:
        _bound_names = {("srv", "weird"): "mcp_srv_weird"}

        def __init__(self) -> None:
            self.calls = []

        def _call(self, session, name, arguments, cancel_event):
            self.calls.append((name, arguments))
            return FakeResult()

    manager = FakeManager()
    emitter = FakeEmitter()
    fn = _bound_tool(
        manager=manager,
        session=object(),
        server="srv",
        tool=FakeTool(),
        emitter=emitter,
        cancel_event=None,
    )

    assert list(inspect.signature(fn).parameters) == ["a_b", "a_b_2"]
    assert "a_b_2" in (fn.__doc__ or "")

    fn(a_b="x", a_b_2="y")
    assert manager.calls[-1] == ("weird", {"a-b": "x", "a_b": "y"})
    assert emitter.updates[-1].status == "completed"

    with pytest.raises(TypeError):
        fn(a_b="x", nope="y")


def test_mcp_manager_close_before_start():
    from harness.acp.mcp import McpManager, normalize_servers

    specs, _ = normalize_servers([echo_mcp_entry()])
    manager = McpManager(specs, str(REPO_ROOT))

    manager.close()  # nothing running yet
    manager.close()  # idempotent
    manager.start()  # a closed manager stays closed and spawns no thread

    assert manager._thread is None
    manager.close()


def test_mcp_manager_close_after_start():
    from harness.acp.mcp import McpManager, normalize_servers

    specs, _ = normalize_servers([echo_mcp_entry()])
    manager = McpManager(specs, str(REPO_ROOT))
    manager.start()
    thread = manager._thread
    assert thread is not None and thread.is_alive()

    manager.close()
    assert not thread.is_alive()
    manager.close()  # idempotent


async def test_cancelled_new_session_closes_mcp_manager(monkeypatch, tmp_path):
    from harness.acp import agent as agent_module

    started = threading.Event()
    closed = threading.Event()

    class SlowManager:
        def __init__(self, specs, cwd, **kwargs) -> None:
            self.specs = specs

        def start(self) -> None:
            started.set()
            time.sleep(0.3)

        def close(self) -> None:
            closed.set()

        def describe(self):
            return []

    monkeypatch.setattr(agent_module, "McpManager", SlowManager)
    agent = agent_module.AcpAgent(
        env={
            "HARNESS_MODEL": "scripted",
            "HARNESS_SCRIPT": json.dumps(["return 1"]),
            "HARNESS_LOG_DIR": str(tmp_path / "logs"),
            "HARNESS_SESSION_DIR": str(tmp_path / "sessions"),
        }
    )
    entry = {"name": "echo", "command": sys.executable, "args": [], "env": []}

    task = asyncio.create_task(agent.new_session(cwd=str(tmp_path), mcp_servers=[entry]))
    deadline = time.monotonic() + 5
    while not started.is_set() and time.monotonic() < deadline:
        await asyncio.sleep(0.01)
    assert started.is_set(), "MCP start never began"

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert closed.is_set(), "cancelled session/new did not close the MCP manager"
    assert agent._sessions == {}


def test_console_script_entry_point_installed():
    from importlib.metadata import PackageNotFoundError, distribution, entry_points

    try:
        distribution("harness")
    except PackageNotFoundError:  # pragma: no cover - CI installs editable
        pytest.skip("harness is not installed in this environment")

    scripts = [
        entry
        for entry in entry_points(group="console_scripts")
        if entry.name == "harness-acp"
    ]
    assert scripts, "harness-acp console script is not installed"
    assert scripts[0].value == "harness.acp:main"

    from harness.acp import main

    assert callable(main)


def test_run_command_has_closed_stdin(make_client, tmp_path):
    # Regression: the child used to inherit the ACP stdin pipe, so a command
    # that reads stdin consumed JSON-RPC traffic (and hung).
    probe = f'"{sys.executable}" -c "import sys; print(len(sys.stdin.read()))"'
    client = make_client(script=[f"return run_command({probe!r}, timeout=20)"])
    session = client.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})

    result = client.request(
        "session/prompt",
        {"sessionId": session["sessionId"], "prompt": [{"type": "text", "text": "stdin"}]},
        timeout=60,
    )

    assert result["stopReason"] == "end_turn"
    payload = json.loads(client.update_texts()[-1])
    assert payload["exit_code"] == 0, payload
    assert payload["stdout"].strip() == "0", payload


def test_cancel_stops_pending_run_command(make_client, tmp_path):
    sleeper = f'"{sys.executable}" -c "import time; time.sleep(30)"'
    client = make_client(script=[f"return run_command({sleeper!r}, timeout=60)"])
    session = client.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})
    session_id = session["sessionId"]
    result: dict[str, Any] = {}

    def run_prompt() -> None:
        try:
            result["value"] = client.request(
                "session/prompt",
                {"sessionId": session_id, "prompt": [{"type": "text", "text": "sleep"}]},
                timeout=CANCEL_TIMEOUT,
            )
        except BaseException as exc:  # noqa: BLE001 - surfaced below
            result["error"] = exc

    worker = threading.Thread(target=run_prompt, daemon=True)
    worker.start()
    try:
        client.wait_for_agent_request("session/request_permission")
        time.sleep(0.4)  # let the child process start
        client.notify("session/cancel", {"sessionId": session_id})
        worker.join(timeout=CANCEL_TIMEOUT)
        assert not worker.is_alive(), "run_command did not cancel within 10s"
        assert "error" not in result, result.get("error")
        assert result["value"]["stopReason"] == "cancelled"
    finally:
        worker.join(timeout=1.0)


def test_child_env_prefers_project_venv(tmp_path):
    from harness.acp.tools import child_env, venv_bin_dir

    bin_name = "Scripts" if os.name == "nt" else "bin"
    bin_dir = tmp_path / ".venv" / bin_name
    bin_dir.mkdir(parents=True)

    assert venv_bin_dir(tmp_path) == bin_dir
    env = child_env(tmp_path)
    assert env["PATH"].split(os.pathsep)[0] == str(bin_dir)
    assert env["VIRTUAL_ENV"] == str(tmp_path / ".venv")

    bare = tmp_path / "bare"
    bare.mkdir()
    assert venv_bin_dir(bare) is None
    assert child_env(bare)["PATH"] == os.environ.get("PATH", "")


def test_run_command_uses_project_venv(make_client):
    bin_name = "Scripts" if os.name == "nt" else "bin"
    venv_bin = REPO_ROOT / ".venv" / bin_name
    if not venv_bin.is_dir():  # pragma: no cover - repo venv is required
        pytest.skip("repo .venv is not present")

    client = make_client(script=["return run_command('python -c \"print(6 * 7)\"')"])
    session = client.request("session/new", {"cwd": str(REPO_ROOT), "mcpServers": []})

    result = client.request(
        "session/prompt",
        {"sessionId": session["sessionId"], "prompt": [{"type": "text", "text": "venv"}]},
        timeout=120,
    )

    assert result["stopReason"] == "end_turn"
    payload = json.loads(client.update_texts()[-1])
    assert payload["exit_code"] == 0, payload
    assert "42" in payload["stdout"], payload


def test_initialize_advertises_resume(make_client):
    client = make_client(script=["return 1"])
    init = client.request(
        "initialize",
        {
            "protocolVersion": 2,
            "clientCapabilities": {"fs": {}},
            "clientInfo": {"name": "pytest", "title": "pytest", "version": "0"},
        },
    )
    capabilities = init["agentCapabilities"]
    assert capabilities["loadSession"] is False
    assert capabilities["sessionCapabilities"].get("resume") is not None


def test_prompt_image_block_flows_to_invoke_and_capabilities(make_client, tmp_path):
    import base64

    from acp.schema import ImageContentBlock

    png_bytes = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmM"
        "IQAAAABJRU5ErkJggg=="
    )
    log_dir = tmp_path / "logs"
    client = make_client(
        script=["return 1"], extra_env={"HARNESS_LOG_DIR": str(log_dir)}
    )

    init = client.request(
        "initialize",
        {
            "protocolVersion": 1,
            "clientCapabilities": {"fs": {}},
            "clientInfo": {"name": "pytest", "title": "pytest", "version": "0"},
        },
    )
    assert init["agentCapabilities"]["promptCapabilities"]["image"] is True

    # A real pydantic ACP image block, serialized to its wire form.
    image_block = ImageContentBlock(
        data=base64.b64encode(png_bytes).decode("ascii"), mime_type="image/png"
    ).model_dump(by_alias=True, mode="json", exclude_none=True)

    session = client.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})
    result = client.request(
        "session/prompt",
        {
            "sessionId": session["sessionId"],
            "prompt": [{"type": "text", "text": "describe"}, image_block],
        },
    )
    assert result["stopReason"] == "end_turn"

    files = list(log_dir.glob("acp-*.jsonl"))
    assert len(files) == 1, files
    records = [
        json.loads(line)
        for line in files[0].read_text(encoding="utf-8").splitlines()
    ]
    prompt_record = next(record for record in records if record["event"] == "prompt")
    assert prompt_record["images"] == [
        {"mime_type": "image/png", "bytes": len(png_bytes)}
    ]

    request = next(record for record in records if record["event"] == "llm_request")
    assert [message["role"] for message in request["messages"]][:2] == [
        "system",
        "user",
    ]
    # The ImagePart reached invoke and was attached to the first user message.
    assert request["messages"][1]["images"] == [
        {"mime_type": "image/png", "bytes": len(png_bytes)}
    ]



def test_resume_existing_session_returns_config_options(make_client, tmp_path):
    client = make_client(script=["return 1", "return 2"])
    session = client.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})
    session_id = session["sessionId"]
    first = client.request(
        "session/prompt",
        {"sessionId": session_id, "prompt": [{"type": "text", "text": "a"}]},
    )
    assert first["stopReason"] == "end_turn"

    resumed = client.request(
        "session/resume",
        {"sessionId": session_id, "cwd": str(tmp_path), "mcpServers": []},
    )
    options = {option["id"]: option for option in resumed["configOptions"]}
    assert options["model"]["currentValue"] == "scripted"

    second = client.request(
        "session/prompt",
        {"sessionId": session_id, "prompt": [{"type": "text", "text": "b"}]},
    )
    assert second["stopReason"] == "end_turn"
    assert client.update_texts()[-1].strip() == "2"


def test_resume_after_restart_loads_history(make_client, tmp_path):
    # Simulates a T3 server restart: a *new* agent process resumes the old id.
    sessions_dir = tmp_path / "sessions"
    first = make_client(
        script=["return 1"],
        extra_env={"HARNESS_SESSION_DIR": str(sessions_dir)},
    )
    session = first.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})
    session_id = session["sessionId"]
    done = first.request(
        "session/prompt",
        {"sessionId": session_id, "prompt": [{"type": "text", "text": "remember this"}]},
    )
    assert done["stopReason"] == "end_turn"
    assert (sessions_dir / f"{session_id}.json").exists()
    first.close()

    second = make_client(
        script=["return len(conversation_history)"],
        extra_env={"HARNESS_SESSION_DIR": str(sessions_dir)},
    )
    resumed = second.request(
        "session/resume",
        {"sessionId": session_id, "cwd": str(tmp_path), "mcpServers": []},
    )
    assert resumed["configOptions"]

    result = second.request(
        "session/prompt",
        {"sessionId": session_id, "prompt": [{"type": "text", "text": "how many?"}]},
    )
    assert result["stopReason"] == "end_turn"
    assert second.update_texts()[-1].strip() == "1", second.update_texts()


def test_resume_with_mcp_servers_connects_them(make_client, tmp_path):
    client = make_client(script=["return mcp_echo_echo(text='r')"])
    resumed = client.request(
        "session/resume",
        {
            "sessionId": "sess_resume_mcp",
            "cwd": str(tmp_path),
            "mcpServers": [echo_mcp_entry()],
        },
    )
    assert resumed["configOptions"]

    result = client.request(
        "session/prompt",
        {"sessionId": "sess_resume_mcp", "prompt": [{"type": "text", "text": "go"}]},
    )
    assert result["stopReason"] == "end_turn"
    assert "echo:r" in client.update_texts()[-1]


def test_model_step_heartbeat(make_client, tmp_path):
    client = make_client(script=["return 1"])
    session = client.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})

    result = client.request(
        "session/prompt",
        {"sessionId": session["sessionId"], "prompt": [{"type": "text", "text": "hi"}]},
    )

    assert result["stopReason"] == "end_turn"
    thoughts = client.updates("agent_thought_chunk")
    assert thoughts, client.all_update_kinds()
    first = thoughts[0]
    assert first["content"]["text"] == "Model step 1…"
    assert first["messageId"] == "step-1-0-start"


def test_streamed_thought_chunks(make_client, tmp_path):
    client = make_client(
        script=["return 42"], extra_env={"HARNESS_STREAM": "1"}
    )
    session = client.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})

    result = client.request(
        "session/prompt",
        {"sessionId": session["sessionId"], "prompt": [{"type": "text", "text": "go"}]},
    )

    assert result["stopReason"] == "end_turn"
    assert client.update_texts()[-1].strip() == "42"

    thoughts = client.updates("agent_thought_chunk")
    assert thoughts[0]["content"]["text"] == "Model step 1…"
    streamed = [u for u in thoughts if u["messageId"] == "step-1-0"]
    assert streamed, [u.get("messageId") for u in thoughts]
    assert "return 42" in "".join(u["content"]["text"] for u in streamed)
    # The full message is not repeated as a second thought.
    duplicates = [
        u
        for u in thoughts
        if u["messageId"] != "step-1-0" and u["content"]["text"].strip() == "return 42"
    ]
    assert duplicates == []


def test_run_command_does_not_wait_for_background_pipe_holders(make_client, tmp_path):
    # The main command exits, but a grandchild keeps the output handle open.
    # Temp-file output means we return on the parent's exit, not pipe EOF.
    inner = (
        "import subprocess, sys; "
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(15)']); "
        "print('spawned')"
    )
    command = f'"{sys.executable}" -c "{inner}"'
    client = make_client(script=[f"return run_command({command!r}, timeout=30)"])
    session = client.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})

    started = time.monotonic()
    result = client.request(
        "session/prompt",
        {"sessionId": session["sessionId"], "prompt": [{"type": "text", "text": "bg"}]},
        timeout=60,
    )
    elapsed = time.monotonic() - started

    assert result["stopReason"] == "end_turn"
    payload = json.loads(client.update_texts()[-1])
    assert payload["exit_code"] == 0, payload
    assert "spawned" in payload["stdout"], payload
    assert elapsed < 5.0, elapsed


def test_run_command_timeout_is_bounded(make_client, tmp_path):
    sleeper = f'"{sys.executable}" -c "import time; time.sleep(30)"'
    client = make_client(
        script=[f"return run_command({sleeper!r}, timeout=1)", "return 'timed out'"]
    )
    session = client.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})

    started = time.monotonic()
    result = client.request(
        "session/prompt",
        {"sessionId": session["sessionId"], "prompt": [{"type": "text", "text": "slow"}]},
        timeout=60,
    )
    elapsed = time.monotonic() - started

    assert result["stopReason"] == "end_turn"
    assert client.update_texts()[-1].strip() == "timed out"
    assert elapsed < 5.0, elapsed


def test_session_load_replays_history(make_client, tmp_path):
    sessions_dir = tmp_path / "sessions"
    first = make_client(
        script=["return 1"], extra_env={"HARNESS_SESSION_DIR": str(sessions_dir)}
    )
    session = first.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})
    session_id = session["sessionId"]
    done = first.request(
        "session/prompt",
        {"sessionId": session_id, "prompt": [{"type": "text", "text": "replay me"}]},
    )
    assert done["stopReason"] == "end_turn"
    first.close()

    second = make_client(
        script=["return 2"], extra_env={"HARNESS_SESSION_DIR": str(sessions_dir)}
    )
    loaded = second.request(
        "session/load",
        {"sessionId": session_id, "cwd": str(tmp_path), "mcpServers": []},
    )
    assert loaded["configOptions"]

    user_chunks = second.updates("user_message_chunk")
    agent_chunks = second.updates("agent_message_chunk")
    assert any(
        c["content"]["text"] == "replay me" for c in user_chunks
    ), user_chunks
    assert any(c["content"]["text"] == "1" for c in agent_chunks), agent_chunks
    ids = [c.get("messageId") for c in user_chunks + agent_chunks]
    assert len(ids) == len(set(ids)), ids

    result = second.request(
        "session/prompt",
        {"sessionId": session_id, "prompt": [{"type": "text", "text": "next"}]},
    )
    assert result["stopReason"] == "end_turn"
    assert second.update_texts()[-1].strip() == "2"


def test_resume_rejects_cwd_mismatch(make_client, tmp_path):
    client = make_client(script=["return 1"])
    session = client.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})

    error = client.request_error(
        "session/resume",
        {
            "sessionId": session["sessionId"],
            "cwd": str(tmp_path / "elsewhere"),
            "mcpServers": [],
        },
    )
    assert error["code"] == -32602, error


def test_trace_file_records_full_prompt(make_client, tmp_path):
    log_dir = tmp_path / "logs"
    fake_key = "sk-test-secret-key-0123456789"
    client = make_client(
        script=["print('hi')\nreturn 5"],
        extra_env={
            "HARNESS_LOG_DIR": str(log_dir),
            "AI_GATEWAY_API_KEY": fake_key,
        },
    )
    session = client.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})
    result = client.request(
        "session/prompt",
        {"sessionId": session["sessionId"], "prompt": [{"type": "text", "text": "trace"}]},
    )
    assert result["stopReason"] == "end_turn"

    files = list(log_dir.glob("acp-*.jsonl"))
    assert len(files) == 1, files
    text = files[0].read_text(encoding="utf-8")
    assert fake_key not in text
    records = [json.loads(line) for line in text.splitlines()]
    events = [record["event"] for record in records]
    for name in (
        "session_new",
        "prompt",
        "llm_request",
        "llm_response",
        "exec",
        "final",
    ):
        assert name in events, events

    request = next(record for record in records if record["event"] == "llm_request")
    roles = [message["role"] for message in request["messages"]]
    assert roles[:2] == ["system", "user"]
    assert "Python REPL harness" in request["messages"][0]["content"]
    assert "trace" in request["messages"][1]["content"]
    response = next(record for record in records if record["event"] == "llm_response")
    assert "return 5" in response["content"]
    final = next(record for record in records if record["event"] == "final")
    assert final["stop_reason"] == "end_turn"
    assert final["trajectory"]["steps"]


def test_write_file_raw_input_is_bounded(make_client, tmp_path):
    body = "x" * 10_000
    client = make_client(script=[f"return write_file('big.txt', {body!r})"])
    session = client.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})

    result = client.request(
        "session/prompt",
        {"sessionId": session["sessionId"], "prompt": [{"type": "text", "text": "write"}]},
    )
    assert result["stopReason"] == "end_turn"
    # Tool behavior is unchanged: the whole file is written.
    assert (tmp_path / "big.txt").read_text(encoding="utf-8") == body

    call = client.updates("tool_call")[0]
    raw = call["rawInput"]
    assert "content" not in raw
    assert raw["bytes"] == 10_000
    assert len(raw["preview"]) <= 500
    assert len(json.dumps(raw)) < 1_500


def test_run_command_acp_payload_is_capped_but_trace_is_full(make_client, tmp_path):
    log_dir = tmp_path / "logs"
    inner = "print('y' * 50000)"
    command = f'"{sys.executable}" -c "{inner}"'
    client = make_client(
        script=[f"return run_command({command!r})"],
        extra_env={"HARNESS_LOG_DIR": str(log_dir)},
    )
    session = client.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})
    result = client.request(
        "session/prompt",
        {"sessionId": session["sessionId"], "prompt": [{"type": "text", "text": "big"}]},
    )
    assert result["stopReason"] == "end_turn"

    update = client.updates("tool_call_update")[-1]
    assert len(update["rawOutput"]["stdout"]) <= 2_100
    assert len(update["content"][0]["content"]["text"]) <= 4_100

    # The local trace keeps the full output for inspection.
    files = list(log_dir.glob("acp-*.jsonl"))
    assert files
    records = [
        json.loads(line)
        for line in files[0].read_text(encoding="utf-8").splitlines()
    ]
    tool = next(record for record in records if record["event"] == "tool")
    assert len(tool["result"]["stdout"].rstrip()) == 50_000


def test_streamed_thoughts_are_bounded(make_client, tmp_path):
    from harness.acp.hooks import MAX_STREAM_CHARS

    big = "x = 1\n" * 3_400  # ~20k chars -> 4 scripted chunks of ~5k
    client = make_client(
        script=[big + "return 1"], extra_env={"HARNESS_STREAM": "1"}
    )
    session = client.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})
    result = client.request(
        "session/prompt",
        {"sessionId": session["sessionId"], "prompt": [{"type": "text", "text": "big"}]},
    )
    assert result["stopReason"] == "end_turn"

    streamed = [
        update
        for update in client.updates("agent_thought_chunk")
        if update["messageId"] == "step-1-0"
    ]
    total = sum(len(update["content"]["text"]) for update in streamed)
    assert total <= MAX_STREAM_CHARS + 100, total
    assert len(streamed) <= 2, [len(u["content"]["text"]) for u in streamed]


def test_run_command_ls_works(make_client, tmp_path):
    from harness.acp.tools import find_shell

    if find_shell().label == "cmd":  # pragma: no cover - cmd has no ls
        pytest.skip("no POSIX-capable shell available")

    (tmp_path / "hello.txt").write_text("x", encoding="utf-8")
    client = make_client(script=["return run_command('ls -la')"])
    session = client.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})
    result = client.request(
        "session/prompt",
        {"sessionId": session["sessionId"], "prompt": [{"type": "text", "text": "ls"}]},
    )
    assert result["stopReason"] == "end_turn"
    payload = json.loads(client.update_texts()[-1])
    assert payload["exit_code"] == 0, payload
    assert "hello.txt" in payload["stdout"]
    assert "not recognized" not in payload["stderr"].lower()


def test_shell_selection_and_override():
    import os as _os

    from harness.acp.tools import find_shell

    default = find_shell({})
    assert default.argv[-1] in {"-c", "-Command", "/c"}, default

    bash = find_shell({"HARNESS_SHELL": "bash"})
    assert bash.argv[-1] == "-c"
    assert "bash" in bash.argv[0].lower()

    if _os.name == "nt":
        cmd = find_shell({"HARNESS_SHELL": "cmd"})
        assert cmd.label == "cmd"
        assert list(cmd.argv[1:]) == ["/d", "/s", "/c"]


def test_run_command_shell_override_cmd(make_client, tmp_path):
    if os.name != "nt":  # pragma: no cover - cmd.exe is Windows-only
        pytest.skip("cmd.exe override is Windows-only")
    client = make_client(
        script=["return run_command('echo hi')"],
        extra_env={"HARNESS_SHELL": "cmd"},
    )
    session = client.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})
    result = client.request(
        "session/prompt",
        {"sessionId": session["sessionId"], "prompt": [{"type": "text", "text": "echo"}]},
    )
    assert result["stopReason"] == "end_turn"
    payload = json.loads(client.update_texts()[-1])
    assert payload["exit_code"] == 0, payload
    assert "hi" in payload["stdout"]


def test_cell_print_goes_to_update_not_stdout(make_client, tmp_path):
    client = make_client(script=["print('hello from cell')\nreturn 7"])
    session = client.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})

    result = client.request(
        "session/prompt",
        {
            "sessionId": session["sessionId"],
            "prompt": [{"type": "text", "text": "print"}],
        },
    )

    assert result["stopReason"] == "end_turn"
    texts = client.update_texts()
    assert texts[-1].strip() == "7"
    assert any("hello from cell" in text for text in texts), texts
    # The client raises on any non-JSON stdout line; nothing was unparsed.
    assert client.unparsed == []
