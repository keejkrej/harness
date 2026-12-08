"""Dynamic scoping for invoke inputs (paper §3)."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

_SCOPE_STACK: ContextVar[tuple[dict[str, Any], ...]] = ContextVar(
    "harness_scope_stack",
    default=(),
)


def current_scope() -> dict[str, Any]:
    """Flatten active scopes; inner names shadow outer ones."""
    merged: dict[str, Any] = {}
    for layer in _SCOPE_STACK.get():
        merged.update(layer)
    return merged


@contextmanager
def scope(**values: Any) -> Iterator[None]:
    """Bind ``values`` into every nested ``invoke`` (including sub-invokes)."""
    stack = _SCOPE_STACK.get()
    token = _SCOPE_STACK.set(stack + (dict(values),))
    try:
        yield
    finally:
        _SCOPE_STACK.reset(token)
