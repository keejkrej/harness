"""Minimal stdio MCP server used by the ACP tests.

Run directly (``python tests/fixtures/mcp_echo_server.py``) as an MCP stdio
server exposing:

* ``echo``  — ``text`` -> ``"echo:<text>"``
* ``fail``  — raises, so the client sees ``isError`` content
* ``with_optional`` — required ``text`` plus optional ``suffix``/``count``
"""

from __future__ import annotations

from mcp.server.mcpserver import MCPServer

server = MCPServer("echo")


@server.tool()
def echo(text: str) -> str:
    """Echo the given text back with a prefix."""
    return f"echo:{text}"


@server.tool()
def fail(message: str) -> str:
    """Always fail with the given message (for error-path tests)."""
    raise RuntimeError(message)


@server.tool()
def with_optional(text: str, suffix: str | None = None, count: int | None = None) -> str:
    """Echo text with an optional suffix and repetition count."""
    body = f"{text}{suffix or ''}"
    return body * (count or 1)


@server.tool()
def slow(seconds: float = 30.0) -> str:
    """Sleep for the given number of seconds (cancellation tests)."""
    import time

    time.sleep(seconds)
    return f"slept:{seconds}"


if __name__ == "__main__":
    server.run()
