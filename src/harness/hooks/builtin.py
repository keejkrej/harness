from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import Any, TextIO

from harness.hooks.base import (
    KIND_AFTER_LLM,
    KIND_BEFORE_EXEC,
    KIND_BEFORE_INVOKE,
    KIND_BEFORE_LLM,
    KIND_ON_ERROR,
    KIND_ON_RETURN,
    Effect,
    Event,
)


@dataclass
class PrintLogger:
    out: TextIO = field(default_factory=lambda: sys.stdout)

    def name(self) -> str:
        return "PrintLogger"

    def handle(self, event: Event) -> Effect:
        w = self.out
        if event.kind == KIND_BEFORE_INVOKE:
            print(f"[harness] invoke start depth={event.depth}", file=w)
        elif event.kind == KIND_AFTER_LLM:
            print(
                f"[harness] llm step={event.step} tokens={event.tokens} cost=${event.cost_usd:.6f}",
                file=w,
            )
        elif event.kind == KIND_BEFORE_EXEC:
            print(f"[harness] exec step={event.step}:\n{event.code}", file=w)
        elif event.kind == KIND_ON_RETURN:
            print(f"[harness] return: {event.value!r}", file=w)
        elif event.kind == KIND_ON_ERROR:
            print(f"[harness] error: {event.error}", file=w)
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
