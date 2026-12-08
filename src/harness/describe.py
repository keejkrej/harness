"""Serialize invoke inputs for the model prompt (JAZ-style)."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from typing import Any

DEFAULT_MAX_LEN = 50_000


def describe(value: Any, *, max_len: int = DEFAULT_MAX_LEN) -> str:
    text = _describe(value)
    if len(text) > max_len:
        return f"{text[:max_len]}… [truncated, {len(text)} chars total]"
    return text


def _describe(value: Any) -> str:
    if value is None:
        return "None"
    if isinstance(value, (bool, int, float)):
        return repr(value)
    if isinstance(value, str):
        return repr(value)
    if isinstance(value, bytes):
        return repr(value[:200]) + ("…" if len(value) > 200 else "")
    if inspect.isfunction(value) or inspect.ismethod(value) or isinstance(value, type):
        return _describe_callable(value)
    if callable(value) and not isinstance(value, type):
        return _describe_callable(value)
    if isinstance(value, Mapping):
        items = list(value.items())
        body = ", ".join(f"{_describe(k)}: {_describe(v)}" for k, v in items[:20])
        extra = f" /* +{len(items) - 20} more */" if len(items) > 20 else ""
        return "{" + body + "}" + extra
    if isinstance(value, (list, tuple, set)):
        seq = list(value)
        body = ", ".join(_describe(v) for v in seq[:20])
        extra = f" /* +{len(seq) - 20} more */" if len(seq) > 20 else ""
        open_b, close_b = ("[", "]") if isinstance(value, list) else ("(", ")") if isinstance(value, tuple) else ("{", "}")
        return open_b + body + close_b + extra
    if hasattr(value, "__dict__"):
        public = {
            k: v
            for k, v in vars(value).items()
            if not k.startswith("_")
        }
        if public:
            return f"{type(value).__name__}({describe(public)})"
    return repr(value)


def _describe_callable(fn: Callable[..., Any] | type) -> str:
    try:
        sig = str(inspect.signature(fn))
    except (TypeError, ValueError):
        sig = "(...)"
    doc = inspect.getdoc(fn) or ""
    name = getattr(fn, "__name__", type(fn).__name__)
    if doc:
        first = doc.strip().splitlines()[0]
        return f"{name}{sig}  # {first}"
    return f"{name}{sig}"
