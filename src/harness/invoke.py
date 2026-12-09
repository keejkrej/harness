"""Core ``invoke`` / ``ainvoke`` agent loop."""

from __future__ import annotations

import asyncio
import logging
import time
from contextvars import ContextVar
from typing import Any, Callable, Literal, overload

from harness.config import ConfigOverride, get_config, scoped_hooks
from harness.hooks.base import (
    KIND_AFTER_EXEC,
    KIND_AFTER_INVOKE,
    KIND_AFTER_LLM,
    KIND_BEFORE_EXEC,
    KIND_BEFORE_INVOKE,
    KIND_BEFORE_LLM,
    KIND_LLM_CHUNK,
    KIND_ON_ERROR,
    KIND_ON_RETURN,
    Event,
    Hook,
    chain,
)
from harness.hooks.builtin import TrajectoryRecorder
from harness.llm import ChatMessage, complete_sync
from harness.repl import PythonREPL
from harness.result import InvokeResult
from harness.scope import current_scope

_DEPTH: ContextVar[int] = ContextVar("harness_invoke_depth", default=0)

log = logging.getLogger("harness.invoke")


def _model_name(model: Any) -> str:
    """Human/model-facing name for tracing (string specs pass through)."""
    if isinstance(model, str):
        return model
    for attribute in ("model_id", "name", "model_name"):
        value = getattr(model, attribute, None)
        if isinstance(value, str) and value:
            return value
    inner = getattr(model, "model", None)
    if isinstance(inner, str) and inner:
        return inner
    return type(model).__name__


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


def _trace_message(message: ChatMessage) -> dict[str, Any]:
    """Trace record for one transcript message (images summarized, not inlined)."""
    record: dict[str, Any] = {"role": message.role, "content": message.content}
    if message.images:
        record["images"] = [
            {"mime_type": image.mime_type, "bytes": len(image.data)}
            for image in message.images
        ]
    return record


def _merge_inputs(inputs: dict[str, Any]) -> dict[str, Any]:
    # Explicit invoke kwargs shadow scoped names for this call only (practical for
    # LLM-authored code). Scoped values still apply to names not re-passed.
    merged = dict(current_scope())
    merged.update(inputs)
    return merged


def _chunk_callback(
    hooks: list[Hook], depth: int, step: int
) -> Callable[[str], None]:
    """Bridge model stream deltas into the hook chain (cancel can abort here)."""

    def on_chunk(chunk: str) -> None:
        if not chunk:
            return
        effect = chain(
            hooks,
            Event(kind=KIND_LLM_CHUNK, depth=depth, step=step, message=chunk),
        )
        if effect.abort:
            raise effect.error or RuntimeError("invoke aborted by hook")

    return on_chunk


def _invoke_impl(
    *positional: Any,
    return_result: bool = False,
    images: list[Any] | None = None,
    **inputs: Any,
) -> Any:
    """Synchronous agent loop — safe to call recursively from the REPL."""
    local_hooks, override = _split_args(positional)
    config = get_config()
    if override is not None:
        config = override.apply(config)

    depth = _DEPTH.get()
    hooks: list[Hook] = list(scoped_hooks()) + list(local_hooks)

    recorder = next((h for h in hooks if isinstance(h, TrajectoryRecorder)), None)
    if return_result and recorder is None:
        recorder = TrajectoryRecorder()
        hooks.append(recorder)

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
            return _invoke_impl(*h, **kw)
        finally:
            _DEPTH.reset(token)

    repl = PythonREPL(
        inputs=merged,
        invoke_fn=sub_invoke,
        recursion_enabled=recursion_enabled,
        exec_timeout=config.exec_timeout,
    )
    protocol = config.protocol
    messages: list[ChatMessage] = [
        ChatMessage(
            role="system",
            content=protocol.system_prompt(recursion_enabled=recursion_enabled),
        ),
        ChatMessage(
            role="user",
            content=protocol.user_prompt(merged),
            images=list(images or []),
        ),
    ]
    # Only request token streaming when a hook actually consumes chunks (the ACP
    # hook does); library users keep the plain non-streaming call.
    wants_chunks = any(
        getattr(hook, "wants_llm_chunks", False) for hook in hooks
    )

    try:
        for step in range(1, config.max_steps + 1):
            transcript_chars = sum(len(m.content) for m in messages)
            effect = chain(
                hooks,
                Event(
                    kind=KIND_BEFORE_LLM,
                    depth=depth,
                    step=step,
                    metadata={
                        "transcript_chars": transcript_chars,
                        # For traces: the exact transcript sent this step.
                        "messages": [
                            _trace_message(m) for m in messages
                        ],
                        "model": _model_name(config.model),
                    },
                ),
            )
            if effect.abort:
                raise effect.error or RuntimeError("invoke aborted by hook")
            if effect.inject_user_message:
                messages.append(
                    ChatMessage(role="user", content=effect.inject_user_message)
                )

            on_chunk = None
            if wants_chunks:
                on_chunk = _chunk_callback(hooks, depth, step)

            started = time.monotonic()
            completion = complete_sync(config.model, messages, on_chunk=on_chunk)
            empty_retries = 0
            if not (completion.content or "").strip():
                # Some providers return reasoning-only payloads. Retry once in
                # the same step before giving up (no extra step accounting).
                empty_retries = 1
                log.warning(
                    "empty model response (step=%s depth=%s); retrying once",
                    step,
                    depth,
                )
                started = time.monotonic()
                completion = complete_sync(
                    config.model, messages, on_chunk=on_chunk
                )
            duration_ms = int((time.monotonic() - started) * 1000)
            effect = chain(
                hooks,
                Event(
                    kind=KIND_AFTER_LLM,
                    depth=depth,
                    step=step,
                    tokens=completion.tokens,
                    cost_usd=completion.cost_usd,
                    message=completion.content,
                    metadata={
                        "raw": completion.raw,
                        "duration_ms": duration_ms,
                        "empty_retries": empty_retries,
                    },
                ),
            )
            if effect.abort:
                raise effect.error or RuntimeError("invoke aborted by hook")

            if not (completion.content or "").strip():
                raise ValueError(
                    "empty model response: the provider returned no content "
                    f"(step {step}, depth {depth})"
                )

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

            exec_started = time.monotonic()
            result = repl.exec(code)
            exec_duration_ms = int((time.monotonic() - exec_started) * 1000)
            effect = chain(
                hooks,
                Event(
                    kind=KIND_AFTER_EXEC,
                    depth=depth,
                    step=step,
                    code=code,
                    value=result.value,
                    error=result.error,
                    metadata={
                        "stdout": result.stdout,
                        "duration_ms": exec_duration_ms,
                    },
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
                if return_result:
                    assert recorder is not None
                    return InvokeResult(
                        value=result.value, trajectory=recorder.trajectory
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


@overload
def invoke(
    *positional: Any,
    return_result: Literal[False] = False,
    **inputs: Any,
) -> Any: ...


@overload
def invoke(
    *positional: Any,
    return_result: Literal[True],
    **inputs: Any,
) -> InvokeResult: ...


def invoke(
    *positional: Any,
    return_result: bool = False,
    images: list[Any] | None = None,
    **inputs: Any,
) -> Any:
    """Synchronous invoke. Safe to call from REPL sub-invokes.

    ``images`` attaches :class:`harness.llm.ImagePart` objects to the first user
    message so multimodal models can see them.
    """
    return _invoke_impl(
        *positional, return_result=return_result, images=images, **inputs
    )


async def ainvoke(
    *positional: Any,
    return_result: bool = False,
    images: list[Any] | None = None,
    **inputs: Any,
) -> Any:
    """Async wrapper around the sync agent loop (runs in a worker thread)."""
    return await asyncio.to_thread(
        _invoke_impl,
        *positional,
        return_result=return_result,
        images=images,
        **inputs,
    )
