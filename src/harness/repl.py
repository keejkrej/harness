"""Python REPL session with live ``__history__`` and recursive ``invoke``."""

from __future__ import annotations

import ast
import contextvars
import io
import threading
import traceback
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class HistoryEntry:
    step: int
    code: str
    stdout: str = ""
    value: Any = None
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "code": self.code,
            "stdout": self.stdout,
            "value": self.value,
            "error": self.error,
        }


@dataclass
class ExecResult:
    stdout: str = ""
    value: Any = None
    returned: bool = False
    error: BaseException | None = None


InvokeFn = Callable[..., Any]


@dataclass
class PythonREPL:
    inputs: dict[str, Any]
    invoke_fn: InvokeFn | None = None
    recursion_enabled: bool = True
    exec_timeout: float | None = None
    history: list[HistoryEntry] = field(default_factory=list)
    globals: dict[str, Any] = field(default_factory=dict)
    _step: int = 0

    def __post_init__(self) -> None:
        self.globals.setdefault("__builtins__", __builtins__)
        self.globals["__history__"] = self.history
        self.globals["history"] = self.history
        for name, value in self.inputs.items():
            self.globals[name] = value
        if self.recursion_enabled and self.invoke_fn is not None:
            self.globals["invoke"] = self._bound_invoke

    def _bound_invoke(self, *hooks: Any, **inputs: Any) -> Any:
        assert self.invoke_fn is not None
        return self.invoke_fn(*hooks, **inputs)

    def exec(self, code: str) -> ExecResult:
        self._step += 1
        stdout_buf = io.StringIO()
        result = ExecResult()
        try:
            with redirect_stdout(stdout_buf), redirect_stderr(stdout_buf):
                if self.exec_timeout and self.exec_timeout > 0:
                    value, returned = _exec_with_timeout(
                        code, self.globals, self.exec_timeout
                    )
                else:
                    value, returned = _exec_with_return(code, self.globals)
            result.stdout = stdout_buf.getvalue()
            result.value = value
            result.returned = returned
        except BaseException as exc:  # noqa: BLE001 — surface to the agent
            result.stdout = stdout_buf.getvalue()
            result.error = exc
            tb = traceback.format_exc()
            if tb not in result.stdout:
                result.stdout += tb

        self.history.append(
            HistoryEntry(
                step=self._step,
                code=code,
                stdout=result.stdout,
                value=result.value,
                error=(
                    None
                    if result.error is None
                    else f"{type(result.error).__name__}: {result.error}"
                ),
            )
        )
        self.globals["__history__"] = self.history
        self.globals["history"] = self.history
        return result


def _exec_with_timeout(
    code: str, namespace: dict[str, Any], timeout: float
) -> tuple[Any, bool]:
    # A daemon thread (not ThreadPoolExecutor) so the *caller* is bounded: the
    # timeout fires immediately instead of after the cell finishes joining.
    # The cell itself cannot be killed; if it overruns it keeps running in the
    # background (daemon, so it never blocks interpreter exit).
    # Contextvars are copied so scoped hooks and the invoke ConfigOverride
    # survive into nested ``invoke`` calls.
    ctx = contextvars.copy_context()
    box: dict[str, Any] = {}

    def target() -> None:
        try:
            box["value"] = _exec_with_return(code, namespace)
        except BaseException as exc:  # noqa: BLE001 - re-raised in the caller
            box["error"] = exc

    thread = threading.Thread(
        target=ctx.run, args=(target,), name="harness-repl-cell", daemon=True
    )
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        raise TimeoutError(f"REPL exec exceeded {timeout}s")
    if "error" in box:
        raise box["error"]
    return box.get("value", (None, False))


def _exec_with_return(code: str, namespace: dict[str, Any]) -> tuple[Any, bool]:
    tree = ast.parse(code, mode="exec")
    if not tree.body:
        return None, False

    module_returns = [n for n in tree.body if isinstance(n, ast.Return)]
    if module_returns:
        body = list(tree.body)
        fn = ast.FunctionDef(
            name="__harness_cell__",
            args=ast.arguments(
                posonlyargs=[],
                args=[],
                kwonlyargs=[],
                kw_defaults=[],
                defaults=[],
            ),
            body=body,
            decorator_list=[],
        )
        mod = ast.Module(body=[fn], type_ignores=[])
        ast.fix_missing_locations(mod)
        ns: dict[str, Any] = {}
        exec(compile(mod, "<harness>", "exec"), namespace, ns)  # noqa: S102
        return ns["__harness_cell__"](), True

    # Trailing expression → show value, but do not finish the invoke.
    if isinstance(tree.body[-1], ast.Expr):
        *prefix, last = tree.body
        if prefix:
            exec(  # noqa: S102
                compile(ast.Module(body=prefix, type_ignores=[]), "<harness>", "exec"),
                namespace,
                namespace,
            )
        value = eval(  # noqa: S307
            compile(ast.Expression(last.value), "<harness>", "eval"),
            namespace,
            namespace,
        )
        return value, False

    exec(compile(tree, "<harness>", "exec"), namespace, namespace)  # noqa: S102
    return None, False
