"""Minimal invoke example.

Uses OPENAI_API_KEY (or any pydantic-ai model string).
"""

from __future__ import annotations

import os

import harness
from harness import configure, invoke
from harness.hooks import PrintLogger, ReturnType


def main() -> None:
    model = os.getenv("HARNESS_MODEL", "openai:gpt-4.1-mini")
    configure(model=model, max_steps=12)

    with PrintLogger():
        total = invoke(
            ReturnType(int),
            task="Return the sum of the numbers",
            numbers=[1, 2, 3, 4, 5],
        )
    print("sum =", total)


if __name__ == "__main__":
    main()
