"""LLM ↔ REPL codec (CodeOnly protocol from the paper)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Protocol as TypingProtocol

from harness.describe import DEFAULT_MAX_LEN, describe

_FENCE_RE = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


class BaseProtocol(TypingProtocol):
    def system_prompt(self, *, recursion_enabled: bool) -> str: ...

    def user_prompt(self, inputs: dict[str, Any]) -> str: ...

    def extract_code(self, content: str) -> str: ...

    def observation(self, *, stdout: str, value: Any, error: BaseException | None) -> str: ...


Protocol = BaseProtocol


@dataclass
class CodeOnlyProtocol:
    max_input_length: int = DEFAULT_MAX_LEN
    max_output_length: int = 20_000

    def system_prompt(self, *, recursion_enabled: bool) -> str:
        lines = [
            "You are an agent inside a Python REPL harness implementing JAZ-style invoke",
            '(paper: "Harness as a Language", arXiv:2609.26891).',
            "",
            "Each turn, write Python that runs in the persistent REPL. Do not explain.",
            "Available:",
            "- return <value>  — finish this invoke and yield the value",
            "- print(...)     — write to the observation stream",
            "- __history__    — prior step records (also aliased as history)",
        ]
        if recursion_enabled:
            lines += [
                "- invoke(**kwargs) — optional recursive sub-agent with named inputs",
                "  Use it only when helpful; pass only the inputs that sub-agent needs.",
                "  You may pass prev_history=__history__ when delegating.",
            ]
        lines += [
            "",
            "Bound inputs are ordinary Python variables (prompts, tools, and data alike).",
            "Structure the work however you like: one statement, several tool calls,",
            "a short script, or multiple turns. There is no required step size or",
            "required use of sub-invokes.",
            "Output ONLY Python code (optional ```python fence).",
            "Do not invent tool results — call the provided callables.",
            "When finished, `return` the result.",
        ]
        return "\n".join(lines)

    def user_prompt(self, inputs: dict[str, Any]) -> str:
        lines = ["Bound inputs:"]
        if not inputs:
            lines.append("(none)")
        for name in sorted(inputs):
            lines.append(
                f"- {name} = {describe(inputs[name], max_len=self.max_input_length)}"
            )
        lines.append("")
        lines.append(
            "Write Python to make progress on the task. "
            "Use a bare `return` when finished."
        )
        return "\n".join(lines)

    def extract_code(self, content: str) -> str:
        content = content.strip()
        if not content:
            raise ValueError("empty model response")
        match = _FENCE_RE.search(content)
        if match:
            return match.group(1).strip()
        return content

    def observation(
        self,
        *,
        stdout: str,
        value: Any,
        error: BaseException | None,
    ) -> str:
        parts: list[str] = []
        if stdout:
            out = stdout
            if len(out) > self.max_output_length:
                out = out[: self.max_output_length] + "…[truncated]"
            parts.append("stdout:\n" + out)
        if error is not None:
            parts.append(f"error: {error!r}")
        elif value is not None:
            parts.append(
                "value: " + describe(value, max_len=self.max_output_length)
            )
        if not parts:
            parts.append("ok (no output)")
        parts.append("\nContinue with more Python, or `return` a result.")
        return "\n".join(parts)
