from __future__ import annotations

import json
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

from harness.hooks.base import (
    KIND_AFTER_EXEC,
    KIND_AFTER_INVOKE,
    KIND_AFTER_LLM,
    KIND_BEFORE_EXEC,
    KIND_BEFORE_INVOKE,
    KIND_BEFORE_LLM,
    KIND_ON_ERROR,
    KIND_ON_RETURN,
    Effect,
    Event,
)
from harness.result import StepRecord, Trajectory


@dataclass
class PrintLogger:
    out: TextIO = field(default_factory=lambda: sys.stdout)
    verbose: bool = True

    def name(self) -> str:
        return "PrintLogger"

    def handle(self, event: Event) -> Effect:
        w = self.out
        if event.kind == KIND_BEFORE_INVOKE:
            print(f"[harness] invoke start depth={event.depth}", file=w)
        elif event.kind == KIND_AFTER_LLM:
            print(
                f"[harness] llm step={event.step} depth={event.depth} "
                f"tokens={event.tokens} cost=${event.cost_usd:.6f}",
                file=w,
            )
        elif event.kind == KIND_BEFORE_EXEC and self.verbose:
            print(f"[harness] exec step={event.step}:\n{event.code}", file=w)
        elif event.kind == KIND_AFTER_EXEC and event.error is not None:
            print(f"[harness] exec error: {event.error}", file=w)
        elif event.kind == KIND_ON_RETURN:
            print(f"[harness] return depth={event.depth}: {event.value!r}", file=w)
        elif event.kind == KIND_ON_ERROR:
            print(f"[harness] error: {event.error}", file=w)
        return Effect()


@dataclass
class FileLogger:
    path: str | Path
    _fh: TextIO | None = field(default=None, init=False, repr=False)

    def name(self) -> str:
        return "FileLogger"

    def _file(self) -> TextIO:
        if self._fh is None:
            p = Path(self.path)
            p.parent.mkdir(parents=True, exist_ok=True)
            self._fh = p.open("a", encoding="utf-8")
        return self._fh

    def handle(self, event: Event) -> Effect:
        row = {
            "kind": event.kind,
            "depth": event.depth,
            "step": event.step,
            "tokens": event.tokens,
            "cost_usd": event.cost_usd,
            "code": event.code[:2000] if event.code else "",
            "error": None if event.error is None else repr(event.error),
            "value": repr(event.value)[:500] if event.value is not None else None,
        }
        self._file().write(json.dumps(row, ensure_ascii=False) + "\n")
        self._file().flush()
        return Effect()


@dataclass
class IterationLimit:
    max_steps: int
    _count: int = 0

    def name(self) -> str:
        return "IterationLimit"

    def handle(self, event: Event) -> Effect:
        if event.kind != KIND_BEFORE_LLM:
            return Effect()
        self._count += 1
        if self.max_steps > 0 and self._count > self.max_steps:
            return Effect(
                abort=True,
                error=RuntimeError(f"iteration limit {self.max_steps} exceeded"),
            )
        return Effect()


@dataclass
class RecursionLimit:
    max_depth: int

    def name(self) -> str:
        return "RecursionLimit"

    def handle(self, event: Event) -> Effect:
        if event.kind != KIND_BEFORE_INVOKE:
            return Effect()
        if self.max_depth >= 0 and event.depth > self.max_depth:
            return Effect(
                abort=True,
                error=RuntimeError(
                    f"recursion limit {self.max_depth} exceeded (depth {event.depth})"
                ),
            )
        return Effect()


@dataclass
class BudgetPool:
    max_cost_usd: float
    _spent: float = 0.0

    def name(self) -> str:
        return "BudgetPool"

    @property
    def spent(self) -> float:
        return self._spent

    def handle(self, event: Event) -> Effect:
        if event.kind == KIND_BEFORE_LLM:
            if self.max_cost_usd > 0 and self._spent >= self.max_cost_usd:
                return Effect(
                    abort=True,
                    error=RuntimeError(
                        f"budget ${self.max_cost_usd:.4f} exhausted "
                        f"(spent ${self._spent:.4f})"
                    ),
                )
        elif event.kind == KIND_AFTER_LLM:
            self._spent += event.cost_usd
            if self.max_cost_usd > 0 and self._spent > self.max_cost_usd:
                return Effect(
                    abort=True,
                    error=RuntimeError(
                        f"budget ${self.max_cost_usd:.4f} exceeded "
                        f"(spent ${self._spent:.4f})"
                    ),
                )
        return Effect()


@dataclass
class TokenBudget:
    max_tokens: int
    _used: int = 0

    def name(self) -> str:
        return "TokenBudget"

    def handle(self, event: Event) -> Effect:
        if event.kind == KIND_AFTER_LLM:
            self._used += event.tokens
            if self.max_tokens > 0 and self._used > self.max_tokens:
                return Effect(
                    abort=True,
                    error=RuntimeError(
                        f"token budget {self.max_tokens} exceeded (used {self._used})"
                    ),
                )
        return Effect()


@dataclass
class ReturnType:
    expected: type[Any]

    def name(self) -> str:
        return "ReturnType"

    def handle(self, event: Event) -> Effect:
        if event.kind != KIND_ON_RETURN:
            return Effect()
        if event.value is None and self.expected is type(None):
            return Effect()
        if not isinstance(event.value, self.expected):
            return Effect(
                reject_return=True,
                reject_reason=(
                    f"expected {self.expected.__name__}, "
                    f"got {type(event.value).__name__}"
                ),
            )
        return Effect()


@dataclass
class ValidateReturn:
    """Reject returns that fail ``predicate(value)``."""

    predicate: Callable[[Any], bool]
    reason: str = "return failed validation"

    def name(self) -> str:
        return "ValidateReturn"

    def handle(self, event: Event) -> Effect:
        if event.kind != KIND_ON_RETURN:
            return Effect()
        try:
            ok = bool(self.predicate(event.value))
        except Exception as exc:  # noqa: BLE001
            return Effect(
                reject_return=True,
                reject_reason=f"{self.reason} (validator error: {exc})",
            )
        if not ok:
            return Effect(reject_return=True, reject_reason=self.reason)
        return Effect()


@dataclass
class ValidateREPLCode:
    """Rewrite or reject code before execution via ``check(code) -> str | None``.

    Return the code unchanged, a rewritten string, or raise/return falsy with message
    via raising ValueError.
    """

    check: Callable[[str], str]

    def name(self) -> str:
        return "ValidateREPLCode"

    def handle(self, event: Event) -> Effect:
        if event.kind != KIND_BEFORE_EXEC:
            return Effect()
        try:
            rewritten = self.check(event.code)
        except Exception as exc:  # noqa: BLE001
            return Effect(abort=True, error=exc)
        if rewritten != event.code:
            return Effect(rewrite_code=rewritten)
        return Effect()


@dataclass
class ContextWindowWarning:
    max_chars: int
    _warned: bool = False

    def name(self) -> str:
        return "ContextWindowWarning"

    def handle(self, event: Event) -> Effect:
        if event.kind != KIND_BEFORE_LLM:
            return Effect()
        chars = int(event.metadata.get("transcript_chars", 0))
        if self.max_chars > 0 and chars >= self.max_chars and not self._warned:
            self._warned = True
            return Effect(
                inject_user_message=(
                    "CONTEXT WINDOW WARNING: the transcript is large.\n"
                    "Delegate remaining work with a sub-invoke, passing __history__, e.g.:\n\n"
                    "result = invoke(\n"
                    "    task=task,\n"
                    "    prev_history=__history__,\n"
                    "    next_steps='continue from where we left off',\n"
                    ")\n"
                    "return result\n"
                )
            )
        return Effect()


@dataclass
class TrajectoryRecorder:
    """Collect a full trajectory for the current invoke (local or scoped)."""

    trajectory: Trajectory = field(default_factory=Trajectory)
    _pending: StepRecord | None = field(default=None, init=False, repr=False)

    def name(self) -> str:
        return "TrajectoryRecorder"

    def handle(self, event: Event) -> Effect:
        if event.kind == KIND_BEFORE_INVOKE:
            self.trajectory.depth = event.depth
        elif event.kind == KIND_AFTER_LLM:
            self._pending = StepRecord(
                step=event.step,
                depth=event.depth,
                code="",
                assistant_message=event.message,
                tokens=event.tokens,
                cost_usd=event.cost_usd,
            )
            self.trajectory.total_tokens += event.tokens
            self.trajectory.total_cost_usd += event.cost_usd
        elif event.kind == KIND_BEFORE_EXEC and self._pending is not None:
            self._pending.code = event.code
        elif event.kind == KIND_AFTER_EXEC and self._pending is not None:
            self._pending.stdout = str(event.metadata.get("stdout", ""))
            self._pending.value = event.value
            self._pending.error = None if event.error is None else repr(event.error)
            self.trajectory.steps.append(self._pending)
            self._pending = None
        elif event.kind == KIND_ON_RETURN:
            self.trajectory.returned = event.value
        elif event.kind == KIND_AFTER_INVOKE:
            self.trajectory.returned = event.value
        elif event.kind == KIND_ON_ERROR:
            self.trajectory.aborted = True
            self.trajectory.error = repr(event.error)
        return Effect()
