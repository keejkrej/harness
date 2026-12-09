"""Local JSONL trace: writing, redaction, caps, and hook records."""

from __future__ import annotations

import json

from harness.acp.trace import MAX_RECORD_CHARS, SessionTrace, TraceHook
from harness.hooks.base import KIND_AFTER_EXEC, KIND_AFTER_LLM, KIND_BEFORE_LLM, Event


def _records(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_session_trace_writes_jsonl_and_redacts_secrets(tmp_path, monkeypatch):
    monkeypatch.setenv("AI_GATEWAY_API_KEY", "sk-live-secret-abcdef123456")
    trace = SessionTrace("sess_trace", log_dir=tmp_path, meta={"cwd": str(tmp_path)})
    trace.write(
        "llm_request",
        messages=[
            {"role": "user", "content": "token sk-live-secret-abcdef123456"},
        ],
        headers="Authorization: Bearer sk-live-secret-abcdef123456",
    )
    trace.write(
        "tool",
        args={"cmd": "curl -H 'Authorization: Bearer abcdefghijklmnopqrstu'"},
    )
    trace.close()

    assert trace.path.parent == tmp_path
    assert trace.path.name.startswith("acp-")
    assert trace.path.name.endswith("sess_trace.jsonl")

    text = trace.path.read_text(encoding="utf-8")
    assert "sk-live-secret-abcdef123456" not in text
    assert "Bearer abcdefghijklmnopqrstu" not in text
    assert "[REDACTED]" in text

    records = _records(trace.path)
    assert [record["event"] for record in records] == [
        "session_new",
        "llm_request",
        "tool",
    ]
    assert records[0]["session"] == "sess_trace"
    assert records[1]["messages"][0]["role"] == "user"


def test_session_trace_caps_single_record_size(tmp_path):
    trace = SessionTrace("sess_big", log_dir=tmp_path)
    trace.write("exec", stdout="z" * 500_000)
    trace.write("llm_response", content="small")
    trace.close()

    lines = trace.path.read_text(encoding="utf-8").splitlines()
    assert len(lines[0]) <= MAX_RECORD_CHARS + 2_000
    json.loads(lines[0])
    assert json.loads(lines[1])["content"] == "small"


def test_trace_hook_records_llm_and_exec_events(tmp_path):
    trace = SessionTrace("sess_hook", log_dir=tmp_path)
    hook = TraceHook(trace, model="test-model")
    hook.handle(
        Event(
            kind=KIND_BEFORE_LLM,
            step=1,
            depth=0,
            metadata={
                "messages": [{"role": "system", "content": "sys"}],
                "model": "test-model",
                "transcript_chars": 3,
            },
        )
    )
    hook.handle(
        Event(
            kind=KIND_AFTER_LLM,
            step=1,
            depth=0,
            message="return 1",
            tokens=3,
            cost_usd=0.5,
            metadata={
                "raw": {"choices": [{"message": {"reasoning_content": "because"}}]},
                "duration_ms": 12,
            },
        )
    )
    hook.handle(
        Event(
            kind=KIND_AFTER_EXEC,
            step=1,
            depth=0,
            code="return 1",
            value=1,
            metadata={"stdout": "hi\n", "duration_ms": 4},
        )
    )
    trace.close()

    records = _records(trace.path)
    assert [record["event"] for record in records] == [
        "llm_request",
        "llm_response",
        "exec",
    ]
    assert records[0]["model"] == "test-model"
    assert records[1]["reasoning"] == "because"
    assert records[1]["duration_ms"] == 12
    assert records[2]["stdout"] == "hi\n"
    assert records[2]["value"] == 1


def test_secret_past_redact_depth_cap_fails_closed(tmp_path):
    trace = SessionTrace("sess_depth", log_dir=tmp_path)
    secret = "Authorization: Bearer abc+def/ghi=jk"

    # Below the depth cap: the normal walk must redact it.
    shallow: dict = {}
    node = shallow
    for _ in range(150):
        child: dict = {}
        node["n"] = child
        node = child
    node["auth"] = secret
    trace.write("tool", shallow=shallow)

    # Past the depth cap: the subtree must be replaced, never serialized raw.
    deep: dict = {}
    node = deep
    for _ in range(250):
        child = {}
        node["n"] = child
        node = child
    node["auth"] = secret
    trace.write("tool", deep=deep)
    trace.close()

    text = trace.path.read_text(encoding="utf-8")
    assert "abc+def/ghi=jk" not in text
    assert "[REDACTED]" in text
    _records(trace.path)  # every line stays valid JSON

    trace = SessionTrace("sess_odd", log_dir=tmp_path)
    trace.write("tool", result=object())  # non-serializable -> repr via default

    cyclic: dict = {}
    cyclic["self"] = cyclic
    trace.write("tool", cyclic=cyclic)

    deep: dict = {}
    node = deep
    for _ in range(3000):
        child: dict = {}
        node["n"] = child
        node = child
    trace.write("tool", deep=deep)

    trace.close()
    # The well-formed record survives; the pathological ones fail closed
    # (best-effort tracing) instead of raising out of ``write``.
    assert _records(trace.path)[0]["event"] == "tool"



def test_redaction_never_breaks_json(tmp_path, monkeypatch):
    token = "sk-live-abcdefghijklmnop1234"
    bearer = "sk-abcdefghijklmnopqrstu"
    ant_key = "sk-ant-abcdefghijklmnopqrstu"
    env_key = "sk-env-secret-abcdef123456"
    monkeypatch.setenv("OPENAI_API_KEY", env_key)

    trace = SessionTrace("sess_redact", log_dir=tmp_path)
    trace.write(
        "tool",
        header=f"Authorization: Bearer {token}",
        # Token immediately before a real quote (becomes an escaped quote in JSON).
        token_before_quote=f'Authorization: Bearer {bearer}" trailing',
        # Token immediately before an escaped quote sequence in the raw string.
        token_before_escaped_quote=f'Authorization: Bearer {bearer}\\" next',
        sk_literal=f"key {ant_key} done",
        env=f"export OPENAI_API_KEY={env_key}",
        unicode_text="em\u2014dash and \u2192 arrow",
        nested=[{"auth": f"Bearer {token}"}, {"k": f"sk-{bearer[3:]}"}],
    )
    trace.close()

    text = trace.path.read_text(encoding="utf-8")
    lines = text.splitlines()
    assert len(lines) == 1

    # The whole point: redaction must not corrupt the JSONL line.
    record = json.loads(lines[0])
    for secret in (token, bearer, ant_key, env_key):
        assert secret not in text
    assert "[REDACTED]" in text

    assert "\u2014" in record["unicode_text"]
    assert "\u2192" in record["unicode_text"]
    assert isinstance(record["nested"], list)
    assert record["nested"][0]["auth"] == "Bearer [REDACTED]"

