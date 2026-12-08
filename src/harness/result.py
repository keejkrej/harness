"""Structured invoke results and trajectories."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class StepRecord:
    step: int
    depth: int
    code: str
    stdout: str = ""
    value: Any = None
    error: str | None = None
    assistant_message: str = ""
    tokens: int = 0
    cost_usd: float = 0.0


@dataclass
class Trajectory:
    depth: int = 0
    steps: list[StepRecord] = field(default_factory=list)
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    returned: Any = None
    aborted: bool = False
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class InvokeResult:
    """Value plus trajectory — returned when ``return_result=True``."""

    value: Any
    trajectory: Trajectory

    def __iter__(self):
        yield self.value
        yield self.trajectory
