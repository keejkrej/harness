"""Entry point: ``python -m harness.acp`` / ``harness-acp``."""

from __future__ import annotations

import asyncio
import logging
import sys
from typing import Any

from acp import run_agent
from acp.core import DEFAULT_STDIO_BUFFER_LIMIT_BYTES

from harness.acp.agent import AcpAgent
from harness.acp.session import ModelNotConfigured
from harness.acp.stdio import stdio_streams


async def _serve(agent: AcpAgent, stdout: Any) -> None:
    reader, writer = await stdio_streams(
        limit=DEFAULT_STDIO_BUFFER_LIMIT_BYTES, stdout=stdout
    )
    await run_agent(agent, input_stream=writer, output_stream=reader)


def main() -> None:
    """Serve the ACP stdio protocol; stdout carries only JSON-RPC frames."""
    # Keep the real stdout for the transport, then point sys.stdout at stderr so
    # any stray Python-level print cannot corrupt the JSON-RPC stream.
    real_stdout = sys.stdout
    sys.stdout = sys.stderr

    logging.basicConfig(
        stream=sys.stderr,
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        agent = AcpAgent()
    except (ModelNotConfigured, RuntimeError) as exc:
        sys.stderr.write(f"harness-acp: {exc}\n")
        sys.stderr.flush()
        raise SystemExit(1) from exc

    try:
        asyncio.run(_serve(agent, real_stdout))
    except KeyboardInterrupt:  # pragma: no cover - interactive shutdown
        raise SystemExit(130) from None


if __name__ == "__main__":
    main()
