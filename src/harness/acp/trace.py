"""Automatic per-session JSONL trace for ACP agent runs.

Every ACP session writes one inspectable JSONL file containing the prompt, the
full model transcript and responses (including raw reasoning), every REPL
execution, tool calls, and the final result. Secrets (gateway API keys,
``Authorization: Bearer …`` headers, ``sk-…`` tokens) are redacted before
anything is written.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import traceback as _traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from harness.hooks.base import (
    KIND_AFTER_EXEC,
    KIND_AFTER_LLM,
    KIND_BEFORE_LLM,
    Effect,
    Event,
)

log = logging.getLogger("harness.acp.trace")

LOG_DIR_ENV = "HARNESS_LOG_DIR"
MAX_RECORD_CHARS = 200_000
REDACTED = "[REDACTED]"

_SECRET_ENV_VARS = ("AI_GATEWAY_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY")
# Applied to record *strings before* serialization, so ``json.dumps`` escapes the
# replacement. Here it is safe to stop a match at a real quote/brace because we
# are looking at the raw Python string, not JSON-encoded text.
_SECRET_PATTERNS = (
    # Authorization headers inside transcript/tool payloads.
    re.compile(r"(?i)(authorization\s*[:=]\s*bearer\s+)[^\s\"',}]+"),
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-]{12,}"),
    # OpenAI/Anthropic-style keys.
    re.compile(r"sk-[A-Za-z0-9_\-]{12,}"),
    re.compile(r"sk-ant-[A-Za-z0-9_\-]{12,}"),
)
# Post-serialization safety net: only patterns that cannot consume a backslash or
# quote, so redacting the already-escaped JSON text can never corrupt it.
_SAFE_SECRET_PATTERNS = (
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-]{12,}"),
    re.compile(r"sk-[A-Za-z0-9_\-]{12,}"),
    re.compile(r"sk-ant-[A-Za-z0-9_\-]{12,}"),
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def default_log_dir() -> Path:
    root = os.environ.get(LOG_DIR_ENV)
    if root:
        return Path(root)
    return Path.home() / ".harness" / "logs" / "acp"


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _safe_id(session_id: str) -> str:
    return re.sub(r"[^0-9A-Za-z_.-]+", "_", session_id) or "session"


def _json_default(value: Any) -> Any:
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        try:
            return dump(mode="json")
        except Exception:  # noqa: BLE001 - best effort
            pass
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        try:
            return to_dict()
        except Exception:  # noqa: BLE001
            pass
    return repr(value)


def _redact(text: str, secrets: tuple[str, ...]) -> str:
    for secret in secrets:
        if secret:
            text = text.replace(secret, REDACTED)
    for pattern in _SECRET_PATTERNS:
        if pattern.groups:
            text = pattern.sub(lambda m: m.group(1) + REDACTED, text)
        else:
            text = pattern.sub(REDACTED, text)
    return text


_MAX_REDACT_DEPTH = 200


def _redact_deep(value: Any, secrets: tuple[str, ...], _depth: int = 0) -> Any:
    """Redact every string inside a record *before* serialization.

    Running redaction on raw Python strings means ``json.dumps`` escapes the
    replacement itself, so a token next to a quote or backslash can never leave
    broken JSON behind. A depth cap keeps a pathological/cyclic structure from
    behaving worse than the plain ``json.dumps`` path it replaces.
    """
    if _depth > _MAX_REDACT_DEPTH:
        # Fail closed: never serialize an unredacted subtree. Replacing it with
        # the redaction marker keeps the JSON valid and guarantees no secret
        # below the cap can leak through.
        return REDACTED
    if isinstance(value, str):
        return _redact(value, secrets)
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, list | tuple):
        return [_redact_deep(item, secrets, _depth + 1) for item in value]
    if isinstance(value, dict):
        return {
            (_redact(key, secrets) if isinstance(key, str) else key): _redact_deep(
                item, secrets, _depth + 1
            )
            for key, item in value.items()
        }
    # Non-JSON objects: normalize (model_dump/to_dict/repr) and recurse so their
    # nested strings are redacted too, instead of being escaped untouched.
    return _redact_deep(_json_default(value), secrets, _depth + 1)


def _redact_post(text: str, secrets: tuple[str, ...]) -> str:
    """Safety net over already-serialized JSON.

    Only literal secret replacement and quote/backslash-free patterns run here;
    anything that could consume an escape sequence is applied pre-serialization.
    """
    for secret in secrets:
        if secret:
            text = text.replace(secret, REDACTED)
    for pattern in _SAFE_SECRET_PATTERNS:
        if pattern.groups:
            text = pattern.sub(lambda m: m.group(1) + REDACTED, text)
        else:
            text = pattern.sub(REDACTED, text)
    return text


def _cap_values(value: Any, limit: int, max_items: int = 200) -> Any:
    """Recursively truncate long strings and huge containers."""
    if isinstance(value, str):
        if len(value) <= limit:
            return value
        return value[:limit] + f"… [truncated {len(value)} chars]"
    if isinstance(value, list):
        capped = [_cap_values(item, limit, max_items) for item in value[:max_items]]
        if len(value) > max_items:
            capped.append(f"… [truncated list, {len(value)} items]")
        return capped
    if isinstance(value, dict):
        items = list(value.items())[:max_items]
        capped = {str(k): _cap_values(v, limit, max_items) for k, v in items}
        if len(value) > max_items:
            capped["…"] = f"[truncated dict, {len(value)} keys]"
        return capped
    return value


def reasoning_from_raw(raw: Any) -> str | None:
    """Best-effort reasoning text from a completion's raw payload."""
    if not isinstance(raw, dict):
        return None
    reasoning = raw.get("reasoning")
    if isinstance(reasoning, str) and reasoning:
        return reasoning
    choices = raw.get("choices") or []
    if choices:
        message = choices[0].get("message") or {}
        for key in ("reasoning_content", "reasoning"):
            value = message.get(key)
            if isinstance(value, str) and value:
                return value
    return None


# ---------------------------------------------------------------------------
# Trace writer
# ---------------------------------------------------------------------------
class SessionTrace:
    """Append-only JSONL trace for one ACP session."""

    def __init__(
        self,
        session_id: str,
        *,
        log_dir: str | Path | None = None,
        meta: dict[str, Any] | None = None,
    ) -> None:
        self.session_id = session_id
        self._dir = Path(log_dir) if log_dir else default_log_dir()
        self._dir.mkdir(parents=True, exist_ok=True)
        self._path = self._dir / f"acp-{_utc_stamp()}-{_safe_id(session_id)}.jsonl"
        self._lock = threading.Lock()
        self._secrets = tuple(
            secret
            for secret in (os.environ.get(var) for var in _SECRET_ENV_VARS)
            if secret
        )
        self._handle = open(self._path, "a", encoding="utf-8")  # noqa: SIM115
        if meta:
            self.write("session_new", **meta)

    @property
    def path(self) -> Path:
        return self._path

    def write(self, kind: str, **fields: Any) -> None:
        """Append one record; never raises (tracing must not break a run)."""
        try:
            record: dict[str, Any] = {
                "ts": datetime.now(timezone.utc).isoformat(),
                "session": self.session_id,
                "event": kind,
            }
            record.update(fields)
            line = self._serialize(record)
            with self._lock:
                handle = self._handle
                if handle is None or handle.closed:
                    return
                handle.write(line + "\n")
                handle.flush()
        except Exception:  # noqa: BLE001 - tracing is best effort
            log.debug("failed to write trace record", exc_info=True)

    def close(self) -> None:
        with self._lock:
            handle, self._handle = self._handle, None
        if handle is not None:
            try:
                handle.close()
            except OSError:  # pragma: no cover
                pass

    # -- internals ----------------------------------------------------------
    def _serialize(self, record: dict[str, Any]) -> str:
        # Redact raw strings first so json.dumps escapes the replacements; a
        # token adjacent to a quote/backslash can then never break the JSON.
        record = _redact_deep(record, self._secrets)
        text = json.dumps(record, ensure_ascii=False, default=_json_default)
        if len(text) > MAX_RECORD_CHARS:
            record = _cap_values(record, MAX_RECORD_CHARS // 8)
            text = json.dumps(record, ensure_ascii=False, default=_json_default)
        if len(text) > MAX_RECORD_CHARS:
            record = _cap_values(record, 2_000, max_items=20)
            text = json.dumps(record, ensure_ascii=False, default=_json_default)
        if len(text) > MAX_RECORD_CHARS:
            text = json.dumps(
                {
                    "ts": record.get("ts"),
                    "session": record.get("session"),
                    "event": record.get("event"),
                    "truncated": True,
                    "preview": text[: MAX_RECORD_CHARS // 2],
                },
                ensure_ascii=False,
            )
        return _redact_post(text, self._secrets)


# ---------------------------------------------------------------------------
# Hook
# ---------------------------------------------------------------------------
class TraceHook:
    """Translate invoke events into trace records (never affects the loop)."""

    def __init__(self, trace: SessionTrace, model: str | None = None) -> None:
        self._trace = trace
        self._model = model

    def name(self) -> str:  # noqa: D102 - Hook protocol
        return "acp_trace"

    def handle(self, event: Event) -> Effect:  # noqa: D102 - Hook protocol
        try:
            if event.kind == KIND_BEFORE_LLM:
                metadata = event.metadata or {}
                self._trace.write(
                    "llm_request",
                    step=event.step,
                    depth=event.depth,
                    model=metadata.get("model", self._model),
                    transcript_chars=metadata.get("transcript_chars"),
                    messages=metadata.get("messages"),
                )
            elif event.kind == KIND_AFTER_LLM:
                metadata = event.metadata or {}
                raw = metadata.get("raw")
                self._trace.write(
                    "llm_response",
                    step=event.step,
                    depth=event.depth,
                    duration_ms=metadata.get("duration_ms"),
                    empty_retries=metadata.get("empty_retries", 0),
                    content=event.message,
                    reasoning=reasoning_from_raw(raw),
                    tokens=event.tokens,
                    cost_usd=event.cost_usd,
                    raw=raw,
                )
            elif event.kind == KIND_AFTER_EXEC:
                metadata = event.metadata or {}
                self._trace.write(
                    "exec",
                    step=event.step,
                    depth=event.depth,
                    duration_ms=metadata.get("duration_ms"),
                    code=event.code,
                    stdout=metadata.get("stdout"),
                    value=event.value,
                    error=(
                        None
                        if event.error is None
                        else _traceback.format_exception_only(
                            type(event.error), event.error
                        )[-1].strip()
                    ),
                )
        except Exception:  # noqa: BLE001 - tracing must never break the loop
            log.debug("trace hook failed", exc_info=True)
        return Effect()
