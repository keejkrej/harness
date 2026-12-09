from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class Event:
    kind: str
    depth: int = 0
    step: int = 0
    code: str = ""
    message: str = ""
    value: Any = None
    cost_usd: float = 0.0
    tokens: int = 0
    error: BaseException | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Effect:
    abort: bool = False
    error: BaseException | None = None
    inject_user_message: str = ""
    rewrite_code: str = ""
    reject_return: bool = False
    reject_reason: str = ""


class Hook(Protocol):
    def name(self) -> str: ...

    def handle(self, event: Event) -> Effect: ...


KIND_BEFORE_INVOKE = "before_invoke"
KIND_AFTER_INVOKE = "after_invoke"
KIND_BEFORE_LLM = "before_llm"
KIND_LLM_CHUNK = "llm_chunk"
KIND_AFTER_LLM = "after_llm"
KIND_BEFORE_EXEC = "before_exec"
KIND_AFTER_EXEC = "after_exec"
KIND_ON_RETURN = "on_return"
KIND_ON_ERROR = "on_error"


def chain(hooks: list[Hook], event: Event) -> Effect:
    out = Effect()
    for hook in hooks:
        if hook is None:
            continue
        effect = hook.handle(event)
        if effect.abort and not out.abort:
            out.abort = True
            out.error = effect.error
        if effect.inject_user_message:
            if out.inject_user_message:
                out.inject_user_message += "\n\n"
            out.inject_user_message += effect.inject_user_message
        if effect.rewrite_code:
            out.rewrite_code = effect.rewrite_code
        if effect.reject_return:
            out.reject_return = True
            if effect.reject_reason:
                out.reject_reason = effect.reject_reason
    return out
