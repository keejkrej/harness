"""Helpers for Vercel AI Gateway models."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import httpx

from harness.llm import ChatMessage, Completion
from harness.openai_http import chat_complete, chat_stream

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

    def complete_stream_sync(
        self, messages: list[ChatMessage], on_chunk: Any
    ) -> Completion:
        """Stream over SSE; fall back to the non-streaming call if rejected."""
        try:
            return chat_stream(
                model=self.model_id,
                messages=messages,
                api_key=self._key(),
                on_chunk=on_chunk,
                base_url=self.base_url,
                temperature=self.temperature,
            )
        except httpx.HTTPStatusError as exc:
            status = getattr(exc.response, "status_code", 0)
            if status in {400, 404, 422}:
                # Gateway rejected `stream: true` before sending any chunk.
                completion = self.complete_sync(messages)
                on_chunk(completion.content)
                return completion
            raise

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
