"""Agent Client Protocol (ACP) stdio server for the harness agent loop.

Importing :mod:`harness` does not import this package; use
``python -m harness.acp`` or the ``harness-acp`` entry point to serve ACP over
stdio (e.g. as a T3 Code "Custom ACP" provider).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from harness.acp.agent import AcpAgent

if TYPE_CHECKING:  # pragma: no cover
    def main() -> None: ...

__all__ = ["AcpAgent", "main"]


def __getattr__(name: str) -> Any:
    # ``harness-acp = harness.acp:main`` resolves this lazily so that running
    # ``python -m harness.acp`` does not import ``__main__`` twice.
    if name == "main":
        from harness.acp.__main__ import main

        return main
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
