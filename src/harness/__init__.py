"""Harness: JAZ-style ``invoke`` agent loop built on Pydantic AI.

Implements the core ideas from *Harness as a Language*
(https://arxiv.org/abs/2609.26891):

1. The LLM writes arbitrary Python that may recursively call ``invoke``.
2. Every input and the REPL ``__history__`` are live variables.
"""

from __future__ import annotations

from harness.config import Config, ConfigOverride, configure, get_config
from harness.gateway import vercel_model
from harness.invoke import ainvoke, invoke
from harness.llm import ScriptedModel
from harness.result import InvokeResult, Trajectory
from harness.scope import scope

__all__ = [
    "Config",
    "ConfigOverride",
    "InvokeResult",
    "ScriptedModel",
    "Trajectory",
    "ainvoke",
    "configure",
    "get_config",
    "invoke",
    "scope",
    "vercel_model",
]

__version__ = "0.3.2"
