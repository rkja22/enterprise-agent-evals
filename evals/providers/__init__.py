"""Provider registry. Gemini is wired first; Anthropic and OpenAI plug in cleanly later."""

from __future__ import annotations

from evals.providers.base import (
    Message,
    Provider,
    ProviderResponse,
    ToolCall,
    ToolDef,
    ToolResult,
    Usage,
)
from evals.providers.gemini import GeminiProvider


def make_provider(model_id: str) -> Provider:
    """Instantiate the right Provider adapter from a model ID (e.g. 'gemini-2.5-flash')."""
    low = model_id.lower()
    if low.startswith("gemini"):
        return GeminiProvider(model_id)
    if low.startswith("claude"):
        raise NotImplementedError(
            "Anthropic adapter not wired yet — plug in evals/providers/anthropic.py once ready."
        )
    if low.startswith(("gpt", "o1", "o3", "o4")):
        raise NotImplementedError(
            "OpenAI adapter not wired yet — plug in evals/providers/openai.py once ready."
        )
    raise ValueError(f"Unknown model family for {model_id!r}")


__all__ = [
    "GeminiProvider",
    "Message",
    "Provider",
    "ProviderResponse",
    "ToolCall",
    "ToolDef",
    "ToolResult",
    "Usage",
    "make_provider",
]
