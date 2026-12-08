"""Live test against Vercel AI Gateway + openai/gpt-6.1-terra."""

from __future__ import annotations

import sys

from harness import configure, invoke, vercel_model
from harness.hooks import PrintLogger, ReturnType


def main() -> None:
    configure(model=vercel_model("openai/gpt-6.1-terra"), max_steps=8)

    with PrintLogger():
        total = invoke(
            ReturnType(int),
            task="Return the sum of the numbers. Use only Python arithmetic.",
            numbers=[11, 22, 33],
        )

    print("RESULT:", total)
    if total != 66:
        print(f"expected 66, got {total!r}", file=sys.stderr)
        raise SystemExit(1)
    print("OK")


if __name__ == "__main__":
    main()
