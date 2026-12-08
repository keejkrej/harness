"""Core ``invoke`` / ``ainvoke`` agent loop."""

from __future__ import annotations

import asyncio
import concurrent.futures
from contextvars import ContextVar
from typing import Any

from harness.config import ConfigOverride, get_config, scoped_hooks
from harness.hooks.base import (
    KIND_AFTER_EXEC,
    KIND_AFTER_INVOKE,
    KIND_AFTER_LLM,
    KIND_BEFORE_EXEC,
    KIND_BEFORE_INVOKE,
    KIND_BEFORE_LLM,
    KIND_ON_ERROR,
    KIND_ON_RETURN,
    Event,
    Hook,
    chain,
)
from harness.llm import ChatMessage, complete_async
from harness.repl import PythonREPL
from harness.scope import current_scope

_DEPTH: ContextVar[int] = ContextVar("harness_invoke_depth", default=0)


def _split_args(
    positional: tuple[Any, ...],
) -> tuple[list[Hook], ConfigOverride | None]:
    hooks: list[Hook] = []
    override: ConfigOverride | None = None
    for arg in positional:
        if isinstance(arg, ConfigOverride):
            if override is not None:
                raise TypeError("at most one ConfigOverride may be passed to invoke")
            override = arg
        else:
            hooks.append(arg)  # type: ignore[arg-type]
    return hooks, override


def _merge_inputs(inputs: dict[str, Any]) -> dict[str, Any]:
    scoped = current_scope()
    conflict = set(scoped) & set(inputs)
    if conflict:
        raise ValueError(
            f"invoke kwargs conflict with scoped names: {sorted(conflict)}. "
            "Nest a new scope(...) instead of re-passing the kwarg."
        )
    merged = dict(scoped)
    merged.update(inputs)
    return merged


async def ainvoke(*positional: Any, **inputs: Any) -> Any:
    """Async invoke agent loop (paper §2.2)."""
    local_hooks, override = _split_args(positional)
    config = get_config()
    if override is not None:
        config = override.apply(config)

    depth = _DEPTH.get()
    hooks: list[Hook] = list(scoped_hooks()) + list(local_hooks)

    effect = chain(hooks, Event(kind=KIND_BEFORE_INVOKE, depth=depth))
    if effect.abort:
        raise effect.error or RuntimeError("invoke aborted by hook")

    merged = _merge_inputs(inputs)
    recursion_enabled = config.recursion_enabled

    def sub_invoke(*h: Any, **kw: Any) -> Any:
        if not recursion_enabled:
            raise RuntimeError("recursive invoke is disabled")
        token = _DEPTH.set(depth + 1)
        try:
            return invoke(*h, **kw)
        finally:
            _DEPTH.reset(token)

    repl = PythonREPL(
        inputs=merged,
        invoke_fn=sub_invoke,
        recursion_enabled=recursion_enabled,
    )
    protocol = config.protocol
    messages: list[ChatMessage] = [
        ChatMessage(
            role="system",
            content=protocol.system_prompt(recursion_enabled=recursion_enabled),
        ),
        ChatMessage(role="user", content=protocol.user_prompt(merged)),
    ]

    try:
        for step in range(1, config.max_steps + 1):
            transcript_chars = sum(len(m.content) for m in messages)
            effect = chain(
                hooks,
                Event(
                    kind=KIND_BEFORE_LLM,
                    depth=depth,
                    step=step,
                    metadata={"transcript_chars": transcript_chars},
                ),
            )
            if effect.abort:
                raise effect.error or RuntimeError("invoke aborted by hook")
            if effect.inject_user_message:
                messages.append(
                    ChatMessage(role="user", content=effect.inject_user_message)
                )

            completion = await complete_async(config.model, messages)
            effect = chain(
                hooks,
                Event(
                    kind=KIND_AFTER_LLM,
                    depth=depth,
                    step=step,
                    tokens=completion.tokens,
                    cost_usd=completion.cost_usd,
                    message=completion.content,
                ),
            )
            if effect.abort:
                raise effect.error or RuntimeError("invoke aborted by hook")

            code = protocol.extract_code(completion.content)
            if effect.rewrite_code:
                code = effect.rewrite_code

            messages.append(ChatMessage(role="assistant", content=completion.content))

            effect = chain(
                hooks,
                Event(kind=KIND_BEFORE_EXEC, depth=depth, step=step, code=code),
            )
            if effect.abort:
                raise effect.error or RuntimeError("invoke aborted by hook")
            if effect.rewrite_code:
                code = effect.rewrite_code

            result = repl.exec(code)
            effect = chain(
                hooks,
                Event(
                    kind=KIND_AFTER_EXEC,
                    depth=depth,
                    step=step,
                    code=code,
                    value=result.value,
                    error=result.error,
                ),
            )
            if effect.abort:
                raise effect.error or RuntimeError("invoke aborted by hook")

            if result.returned and result.error is None:
                effect = chain(
                    hooks,
                    Event(
                        kind=KIND_ON_RETURN,
                        depth=depth,
                        step=step,
                        value=result.value,
                    ),
                )
                if effect.reject_return:
                    messages.append(
                        ChatMessage(
                            role="user",
                            content=(
                                f"Return rejected: {effect.reject_reason}\n"
                                "Continue and return a value that satisfies the constraint."
                            ),
                        )
                    )
                    continue
                chain(
                    hooks,
                    Event(kind=KIND_AFTER_INVOKE, depth=depth, value=result.value),
                )
                return result.value

            observation = protocol.observation(
                stdout=result.stdout,
                value=result.value,
                error=result.error,
            )
            messages.append(ChatMessage(role="user", content=observation))

        raise RuntimeError(f"invoke exceeded max_steps={config.max_steps}")
    except BaseException as exc:
        chain(hooks, Event(kind=KIND_ON_ERROR, depth=depth, error=exc))
        raise


def invoke(*positional: Any, **inputs: Any) -> Any:
    """Synchronous invoke. Safe to call from REPL sub-invokes."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(ainvoke(*positional, **inputs))

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(lambda: asyncio.run(ainvoke(*positional, **inputs)))
        return fut.result()
