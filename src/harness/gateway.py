"""Helpers for Vercel AI Gateway models."""

from __future__ import annotations

import os
from dataclasses import dataclass

from harness.llm import ChatMessage, Completion
from harness.openai_http import chat_complete

DEFAULT_BASE_URL = "https://ai-gateway.vercel.sh/v1"


@dataclass
class GatewayModel:
    """Sync OpenAI-compatible completer pointed at Vercel AI Gateway."""

    model_id: str = "openai/gpt-6.1-terra"
    api_key: str | None = None
    base_url: str = DEFAULT_BASE_URL
    temperature: float = 0.2

    def _key(self) -> str:
        key = self.api_key or os.environ.get("AI_GATEWAY_API_KEY")
        if not key:
            raise ValueError(
                "AI_GATEWAY_API_KEY is not set; pass api_key=... or export the env var"
            )
        return key

    def complete_sync(self, messages: list[ChatMessage]) -> Completion:
        return chat_complete(
            model=self.model_id,
            messages=messages,
            api_key=self._key(),
            base_url=self.base_url,
            temperature=self.temperature,
        )

    async def complete(self, messages: list[ChatMessage]) -> Completion:
        return self.complete_sync(messages)


def vercel_model(
    model_id: str = "openai/gpt-6.1-terra",
    *,
    api_key: str | None = None,
    base_url: str = DEFAULT_BASE_URL,
) -> GatewayModel:
    """Build a gateway model for ``configure(model=...)`` / ``invoke``."""
    return GatewayModel(model_id=model_id, api_key=api_key, base_url=base_url)
