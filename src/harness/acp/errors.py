"""Exceptions shared by the ACP integration (kept dependency-free)."""

from __future__ import annotations


class InvokeCancelled(Exception):
    """Raised inside the agent loop when the ACP client cancels a prompt."""
