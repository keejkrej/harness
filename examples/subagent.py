"""Recursive sub-invoke example (paper property 1)."""

from __future__ import annotations

import os

from harness import configure, invoke, scope
from harness.hooks import PrintLogger


def double(n: int) -> int:
    """Return n * 2."""
    return n * 2


def main() -> None:
    configure(model=os.getenv("HARNESS_MODEL", "openai:gpt-4.1-mini"), max_steps=20)

    with PrintLogger(), scope(double=double):
        result = invoke(
            task=(
                "Use a sub-invoke to double each number in `numbers`, "
                "then return the list of doubled values."
            ),
            numbers=[2, 3, 5],
        )
    print(result)


if __name__ == "__main__":
    main()
