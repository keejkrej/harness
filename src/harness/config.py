"""Global and scoped configuration."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import Any, Iterator

from pydantic_ai.models import Model

from harness.hooks.base import Hook
from harness.llm import Completer
from harness.protocol import BaseProtocol, CodeOnlyProtocol

ModelLike = str | Model | Completer

_CONFIG: ContextVar[Config | None] = ContextVar("harness_config", default=None)
_SCOPED_HOOKS: ContextVar[tuple[Hook, ...]] = ContextVar(
    "harness_scoped_hooks",
    default=(),
)
_GLOBAL: Config | None = None


@dataclass(frozen=True)
class Config:
    model: ModelLike
    protocol: BaseProtocol = None  # type: ignore[assignment]
    max_steps: int = 30
    recursion_enabled: bool = True
    # None = run REPL cells in-process (required for nested invoke on Windows).
    exec_timeout: float | None = None

    def __post_init__(self) -> None:
        if self.protocol is None:
            object.__setattr__(self, "protocol", CodeOnlyProtocol())


class ConfigOverride:
    """Temporary config override — context manager (scoped) or invoke arg (local)."""

    def __init__(
        self,
        *,
        model: ModelLike | None = None,
        protocol: BaseProtocol | None = None,
        max_steps: int | None = None,
        recursion_enabled: bool | None = None,
        exec_timeout: float | None = None,
    ) -> None:
        self.model = model
        self.protocol = protocol
        self.max_steps = max_steps
        self.recursion_enabled = recursion_enabled
        self.exec_timeout = exec_timeout
        self._token = None

    def apply(self, config: Config) -> Config:
        kwargs: dict[str, Any] = {}
        if self.model is not None:
            kwargs["model"] = self.model
        if self.protocol is not None:
            kwargs["protocol"] = self.protocol
        if self.max_steps is not None:
            kwargs["max_steps"] = self.max_steps
        if self.recursion_enabled is not None:
            kwargs["recursion_enabled"] = self.recursion_enabled
        if self.exec_timeout is not None:
            kwargs["exec_timeout"] = self.exec_timeout
        return replace(config, **kwargs) if kwargs else config

    def __enter__(self) -> ConfigOverride:
        current = get_config()
        self._token = _CONFIG.set(self.apply(current))
        return self

    def __exit__(self, *exc: object) -> None:
        if self._token is not None:
            _CONFIG.reset(self._token)
            self._token = None


def configure(
    *,
    model: ModelLike | None = None,
    protocol: BaseProtocol | None = None,
    max_steps: int | None = None,
    recursion_enabled: bool | None = None,
    exec_timeout: float | None = None,
) -> None:
    """Set process-wide defaults. ``model`` is required the first time."""
    global _GLOBAL
    base = _GLOBAL
    if base is None:
        if model is None:
            raise ValueError("configure(model=...) is required before the first invoke")
        base = Config(model=model)
    override = ConfigOverride(
        model=model,
        protocol=protocol,
        max_steps=max_steps,
        recursion_enabled=recursion_enabled,
        exec_timeout=exec_timeout,
    )
    _GLOBAL = override.apply(base)
    _CONFIG.set(_GLOBAL)


def get_config() -> Config:
    cfg = _CONFIG.get()
    if cfg is not None:
        return cfg
    if _GLOBAL is None:
        raise ValueError(
            "No model configured. Call harness.configure(model='openai:gpt-4.1-mini') "
            "or pass ConfigOverride(model=...) to invoke."
        )
    return _GLOBAL


def scoped_hooks() -> tuple[Hook, ...]:
    return _SCOPED_HOOKS.get()


@contextmanager
def push_scoped_hooks(*hooks: Hook) -> Iterator[None]:
    stack = _SCOPED_HOOKS.get()
    token = _SCOPED_HOOKS.set(stack + tuple(hooks))
    try:
        yield
    finally:
        _SCOPED_HOOKS.reset(token)


# Allow hooks used as context managers to register themselves as scoped.
def install_hook_context_managers() -> None:
    from harness.hooks import builtin as b

    for cls in (
        b.BudgetPool,
        b.IterationLimit,
        b.RecursionLimit,
        b.PrintLogger,
        b.FileLogger,
        b.ReturnType,
        b.ValidateReturn,
        b.ValidateREPLCode,
        b.TokenBudget,
        b.TrajectoryRecorder,
        b.ContextWindowWarning,
    ):
        if getattr(cls, "_harness_cm", False):
            continue

        def __enter__(self: Any, _cls: type = cls) -> Any:
            stack = _SCOPED_HOOKS.get()
            self._harness_hook_token = _SCOPED_HOOKS.set(stack + (self,))
            return self

        def __exit__(self: Any, *exc: object) -> None:
            token = getattr(self, "_harness_hook_token", None)
            if token is not None:
                _SCOPED_HOOKS.reset(token)
                self._harness_hook_token = None

        cls.__enter__ = __enter__  # type: ignore[attr-defined]
        cls.__exit__ = __exit__  # type: ignore[attr-defined]
        cls._harness_cm = True  # type: ignore[attr-defined]


install_hook_context_managers()
