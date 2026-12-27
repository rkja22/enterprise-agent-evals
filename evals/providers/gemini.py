"""Google Gemini adapter over the official `google-genai` SDK.

Supports Google AI Studio free-tier keys (`GEMINI_API_KEY` in `.env` or environment) with
automatic exponential backoff on 429 rate-limit responses.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from evals.providers.base import (
    Message,
    Provider,
    ProviderResponse,
    ToolCall,
    ToolDef,
    Usage,
)

# List prices (USD per 1M tokens, paid tier reference for cost/quality comparison charts).
GEMINI_PRICING: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-3.5-flash": (0.30, 2.50),
    "gemini-3.5-pro": (1.25, 10.00),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-pro": (1.25, 10.00),
}


def _to_gemini_tools(tools: list[ToolDef]) -> list[types.Tool] | None:
    if not tools:
        return None
    decls = [
        types.FunctionDeclaration(
            name=t.name,
            description=t.description,
            parameters_json_schema=t.input_schema,
        )
        for t in tools
    ]
    return [types.Tool(function_declarations=decls)]


def _to_gemini_contents(messages: list[Message]) -> list[types.Content]:
    """Convert normalized conversation history to Gemini `types.Content` turns."""
    contents: list[types.Content] = []
    for msg in messages:
        if msg.role == "assistant" and isinstance(msg.raw, types.Content):
            # Preserve exact native Content (including any Gemini thought signatures).
            contents.append(msg.raw)
            continue

        if msg.role == "user":
            contents.append(types.Content(role="user", parts=[types.Part.from_text(text=msg.text)]))
        elif msg.role == "assistant":
            parts: list[types.Part] = []
            if msg.text:
                parts.append(types.Part.from_text(text=msg.text))
            for tc in msg.tool_calls:
                parts.append(types.Part.from_function_call(name=tc.name, args=tc.args))
            if parts:
                contents.append(types.Content(role="model", parts=parts))
        elif msg.role == "tool":
            parts = []
            for tr in msg.tool_results:
                try:
                    parsed = json.loads(tr.content)
                    payload = parsed if isinstance(parsed, dict) else {"result": parsed}
                except json.JSONDecodeError:
                    payload = {"error": tr.content} if tr.is_error else {"result": tr.content}
                parts.append(types.Part.from_function_response(name=tr.name, response=payload))
            contents.append(types.Content(role="user", parts=parts))
    return contents


def _extract_usage(resp: Any) -> Usage:
    um = getattr(resp, "usage_metadata", None)
    if um is None:
        return Usage()
    prompt_toks = int(getattr(um, "prompt_token_count", 0) or 0)
    cand_toks = int(getattr(um, "candidates_token_count", 0) or 0)
    thought_toks = int(getattr(um, "thoughts_token_count", 0) or 0)
    cached_toks = int(getattr(um, "cached_content_token_count", 0) or 0)
    return Usage(
        input_tokens=prompt_toks,
        output_tokens=cand_toks + thought_toks,
        cached_tokens=cached_toks,
    )


def _parse_response(resp: Any, latency_ms: float) -> ProviderResponse:
    text_parts: list[str] = []
    tool_calls: list[ToolCall] = []
    raw_content = None

    candidates = getattr(resp, "candidates", None) or []
    if candidates and getattr(candidates[0], "content", None) is not None:
        raw_content = candidates[0].content
        for idx, part in enumerate(raw_content.parts or []):
            # Skip internal thinking parts when assembling the user-visible final answer.
            if getattr(part, "thought", False):
                continue
            if getattr(part, "text", None):
                text_parts.append(part.text)
            fc = getattr(part, "function_call", None)
            if fc is not None:
                call_id = getattr(fc, "id", None) or f"gemini_call_{idx}_{fc.name}"
                tool_calls.append(
                    ToolCall(
                        id=str(call_id),
                        name=str(fc.name),
                        args=dict(fc.args) if fc.args else {},
                    )
                )

    return ProviderResponse(
        text="".join(text_parts).strip(),
        tool_calls=tool_calls,
        usage=_extract_usage(resp),
        latency_ms=latency_ms,
        raw_message=raw_content,
    )


class GeminiProvider(Provider):
    """Google AI Studio / Gemini adapter via `google-genai`."""

    provider_name = "gemini"

    def __init__(
        self,
        model_id: str = "gemini-2.5-flash",
        *,
        api_key: str | None = None,
        client: Any = None,
        max_retries: int = 5,
        base_backoff_s: float = 4.0,
    ):
        load_dotenv()
        self.model_id = model_id
        self.max_retries = max_retries
        self.base_backoff_s = base_backoff_s
        self.price_per_1m_in, self.price_per_1m_out = GEMINI_PRICING.get(model_id, (0.30, 2.50))

        if client is not None:
            self.client = client
        else:
            key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
            if not key:
                raise RuntimeError(
                    "GEMINI_API_KEY not found. Add it to .env (see .env.example) or export it."
                )
            self.client = genai.Client(api_key=key)

    def _call_with_retry(self, contents: Any, config: types.GenerateContentConfig) -> Any:
        delay = self.base_backoff_s
        for attempt in range(self.max_retries):
            try:
                return self.client.models.generate_content(
                    model=self.model_id,
                    contents=contents,
                    config=config,
                )
            except genai_errors.APIError as exc:
                status = getattr(exc, "code", None)
                is_retryable = status in {429, 500, 502, 503, 504}
                if not is_retryable or attempt == self.max_retries - 1:
                    raise
                time.sleep(delay)
                delay = min(delay * 2, 60.0)
        raise RuntimeError("Unreachable retry exit")

    def complete(
        self,
        system: str,
        messages: list[Message],
        tools: list[ToolDef],
        *,
        temperature: float = 0.0,
    ) -> ProviderResponse:
        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=temperature,
            tools=_to_gemini_tools(tools),
        )
        contents = _to_gemini_contents(messages)
        t0 = time.perf_counter()
        resp = self._call_with_retry(contents, config)
        latency_ms = (time.perf_counter() - t0) * 1000
        return _parse_response(resp, latency_ms)

    def complete_json(
        self,
        system: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
    ) -> tuple[dict[str, Any], Usage]:
        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=temperature,
            response_mime_type="application/json",
        )
        t0 = time.perf_counter()
        resp = self._call_with_retry(user_prompt, config)
        parsed = _parse_response(resp, (time.perf_counter() - t0) * 1000)
        return json.loads(parsed.text), parsed.usage
