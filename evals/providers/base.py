"""Provider-agnostic LLM interface for the eval harness.

Every model family (Gemini now; Anthropic and OpenAI later) implements `Provider` so the
agent loop (`evals/runner.py`) and LLM judge (`evals/judge.py`) stay completely provider-neutral
while still capturing exact per-API token counts and native message payloads.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ToolDef:
    """Normalized MCP tool definition passed to any LLM provider."""

    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass(frozen=True)
class ToolCall:
    """One tool invocation requested by the LLM."""

    id: str
    name: str
    args: dict[str, Any]


@dataclass(frozen=True)
class ToolResult:
    """Result returned by the MCP server for one ToolCall."""

    call_id: str
    name: str
    content: str
    is_error: bool = False


@dataclass
class Message:
    """One turn in a normalized multi-turn conversation."""

    role: str  # "user" | "assistant" | "tool"
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_results: list[ToolResult] = field(default_factory=list)
    # Provider-native message object (e.g. Gemini types.Content with thought signatures).
    raw: Any = None


@dataclass(frozen=True)
class Usage:
    """Exact token counts returned by the model API."""

    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cached_tokens=self.cached_tokens + other.cached_tokens,
        )


@dataclass
class ProviderResponse:
    """One LLM completion step (either tool calls, final text, or both)."""

    text: str
    tool_calls: list[ToolCall]
    usage: Usage
    latency_ms: float
    raw_message: Any = None


class Provider(ABC):
    """Interface implemented by Gemini, Anthropic, and OpenAI adapters."""

    provider_name: str
    model_id: str
    # USD per 1M tokens (used for cost_usd & "$ per 100 tasks" reporting)
    price_per_1m_in: float = 0.0
    price_per_1m_out: float = 0.0

    def cost_usd(self, usage: Usage) -> float:
        return (
            usage.input_tokens * self.price_per_1m_in
            + usage.output_tokens * self.price_per_1m_out
        ) / 1_000_000

    @abstractmethod
    def complete(
        self,
        system: str,
        messages: list[Message],
        tools: list[ToolDef],
        *,
        temperature: float = 0.0,
    ) -> ProviderResponse:
        """Run one chat/tool-calling step."""

    @abstractmethod
    def complete_json(
        self,
        system: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
    ) -> tuple[dict[str, Any], Usage]:
        """Run a single structured JSON completion (used by the LLM judge)."""
