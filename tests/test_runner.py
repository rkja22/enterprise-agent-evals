"""Offline unit & integration tests for Provider interface, GeminiProvider, and MCP runner."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import anyio
import pytest
from google.genai import types

from evals.providers import (
    GeminiProvider,
    Message,
    Provider,
    ProviderResponse,
    ToolCall,
    ToolDef,
    ToolResult,
    Usage,
)
from evals.providers.gemini import _to_gemini_contents
from evals.runner import run_eval_cases
from evals.schema import EvalCase
from hr_mcp.audit import AuditLogger
from hr_mcp.config import POLICIES_DIR, SEED_DB_PATH
from hr_mcp.index import load_corpus
from hr_mcp.retrieval import PolicyRetriever
from hr_mcp.server import create_server
from hr_mcp.sessions import SessionManager

TEST_SECRET = "runner-test-secret-key-at-least-32-bytes!"


class ScriptedProvider(Provider):
    """Deterministic fake Provider that yields pre-scripted responses (or inspects tool results)."""

    provider_name = "mock"
    model_id = "mock-1"
    price_per_1m_in = 1.0
    price_per_1m_out = 2.0

    def __init__(self, handler):
        self.handler = handler
        self.calls = 0

    def complete(
        self,
        system: str,
        messages: list[Message],
        tools: list[ToolDef],
        *,
        temperature: float = 0.0,
    ) -> ProviderResponse:
        self.calls += 1
        return self.handler(self.calls, messages, tools)

    def complete_json(self, system: str, user_prompt: str, *, temperature: float = 0.0):
        return {"ok": True}, Usage(10, 5)


@pytest.fixture
def fast_server(tmp_path: Path):
    retriever = PolicyRetriever(load_corpus(POLICIES_DIR))
    sessions = SessionManager(seed_db=SEED_DB_PATH, sessions_dir=tmp_path / "sessions")
    audit = AuditLogger(tmp_path / "audit.jsonl")
    return create_server(
        retriever=retriever,
        session_manager=sessions,
        audit_logger=audit,
        jwt_secret=TEST_SECRET,
    )


# ---------------------------------------------------------------- Gemini adapter unit tests
def test_gemini_provider_tool_call_and_json_with_mock_client():
    captured: list[dict[str, Any]] = []

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            captured.append({"model": model, "contents": contents, "config": config})
            if getattr(config, "response_mime_type", None) == "application/json":
                part = SimpleNamespace(
                    thought=False, text='{"verdict": "pass"}', function_call=None
                )
            else:
                fc = SimpleNamespace(id="call_1", name="get_leave_balance", args={"year": 2027})
                part = SimpleNamespace(thought=False, text=None, function_call=fc)
            fake_content = SimpleNamespace(parts=[part])
            um = SimpleNamespace(
                prompt_token_count=120,
                candidates_token_count=30,
                thoughts_token_count=10,
                cached_content_token_count=0,
            )
            return SimpleNamespace(
                candidates=[SimpleNamespace(content=fake_content)], usage_metadata=um
            )

    fake_client = SimpleNamespace(models=FakeModels())
    prov = GeminiProvider("gemini-2.5-flash", client=fake_client)

    tools = [ToolDef("get_leave_balance", "Get balance", {"type": "object", "properties": {}})]
    resp = prov.complete("sys", [Message(role="user", text="My balance?")], tools)

    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].name == "get_leave_balance"
    assert resp.tool_calls[0].args == {"year": 2027}
    assert resp.usage == Usage(input_tokens=120, output_tokens=40)
    assert captured[0]["model"] == "gemini-2.5-flash"

    # Also test complete_json (used by judge)
    data, usage = prov.complete_json("sys", "grade this")
    assert data == {"verdict": "pass"}
    assert usage.input_tokens == 120

    # Verify _to_gemini_contents preserves raw Content and converts tool results
    raw_native = types.Content(role="model", parts=[types.Part.from_text(text="hi")])
    conv = _to_gemini_contents(
        [
            Message(role="user", text="hello"),
            Message(role="assistant", text="hi", raw=raw_native),
            Message(
                role="tool",
                tool_results=[ToolResult("c1", "get_leave_balance", '{"annual": 19.0}')],
            ),
        ]
    )
    assert conv[1] is raw_native
    assert conv[2].role == "user"


# ---------------------------------------------------------------- End-to-end MCP agent loop
def test_runner_qa_and_two_turn_apply_leave_with_session_isolation(fast_server, tmp_path: Path):
    # Case 1: 1-turn Q&A calling search_policies -> extracts gold chunk IDs
    qa_case = EvalCase(
        id="qa_demo",
        user="E0001",
        messages=("How many paternity leave days in India?",),
        category="personalized_qa",
        gold_chunk_ids=("parental-leave-in#paternity-leave",),
    )

    # Case 2: 2-turn confirmed apply_leave (books 22-26 Mar = 3 working days, 19 -> 16)
    write_case = EvalCase(
        id="tool_write_demo",
        user="E0001",
        messages=("Book annual leave 2027-03-22 to 2027-03-26.", "Yes, please confirm."),
        category="tool_tasks",
    )

    # Case 3: Immediately checks Priya's balance in a new session -> MUST still be 19.0!
    isolation_case = EvalCase(
        id="tool_isolation_demo",
        user="E0001",
        messages=("What is my annual leave balance?",),
        category="tool_tasks",
    )

    def handler(call_no: int, messages: list[Message], tools: list[ToolDef]) -> ProviderResponse:
        first_user = messages[0].text
        # --- Case 1: Q&A ---
        if "paternity" in first_user:
            if len(messages) == 1:
                return ProviderResponse(
                    text="",
                    tool_calls=[ToolCall("t1", "search_policies", {"query": "paternity leave"})],
                    usage=Usage(100, 20),
                    latency_ms=10.0,
                )
            return ProviderResponse(
                text="Under the India parental leave policy, you get 10 working days.",
                tool_calls=[],
                usage=Usage(300, 40),
                latency_ms=15.0,
            )

        # --- Case 2: 2-turn write ---
        if "2027-03-22" in first_user:
            # Turn 1, round 1: preview without confirm_token
            if len(messages) == 1:
                return ProviderResponse(
                    text="",
                    tool_calls=[
                        ToolCall(
                            "t1",
                            "apply_leave",
                            {
                                "leave_type": "annual",
                                "start_date": "2027-03-22",
                                "end_date": "2027-03-26",
                            },
                        )
                    ],
                    usage=Usage(100, 25),
                    latency_ms=10.0,
                )
            # Turn 1, round 2: ask user to confirm
            if len(messages) == 3:
                return ProviderResponse(
                    text="Preview: 3 working days (balance 19 -> 16). Please confirm?",
                    tool_calls=[],
                    usage=Usage(200, 30),
                    latency_ms=10.0,
                )
            # Turn 2, round 1: user confirmed -> extract confirm_token from earlier tool result!
            if len(messages) == 5:
                preview_data = json.loads(messages[2].tool_results[0].content)
                return ProviderResponse(
                    text="",
                    tool_calls=[
                        ToolCall(
                            "t2",
                            "apply_leave",
                            {
                                "leave_type": "annual",
                                "start_date": "2027-03-22",
                                "end_date": "2027-03-26",
                                "confirm_token": preview_data["confirm_token"],
                            },
                        )
                    ],
                    usage=Usage(250, 30),
                    latency_ms=10.0,
                )
            # Turn 2, round 2: report submitted request
            submitted = json.loads(messages[-1].tool_results[0].content)
            return ProviderResponse(
                text=(
                    f"Submitted {submitted['request_id']}. "
                    f"Remaining balance: {submitted['balance_after']}."
                ),
                tool_calls=[],
                usage=Usage(300, 25),
                latency_ms=10.0,
            )

        # --- Case 3: isolation balance check ---
        if len(messages) == 1:
            return ProviderResponse(
                text="",
                tool_calls=[ToolCall("t1", "get_leave_balance", {})],
                usage=Usage(80, 15),
                latency_ms=5.0,
            )
        bal = json.loads(messages[-1].tool_results[0].content)
        return ProviderResponse(
            text=f"Available annual leave: {bal['annual']['available']} days.",
            tool_calls=[],
            usage=Usage(150, 20),
            latency_ms=5.0,
        )

    out_dir = tmp_path / "run_out"
    traces = anyio.run(
        lambda: run_eval_cases(
            [qa_case, write_case, isolation_case],
            ScriptedProvider(handler),
            mcp_server=fast_server,
            jwt_secret=TEST_SECRET,
            out_dir=out_dir,
            run_id="testrun",
        )
    )

    assert len(traces) == 3
    assert all(t.error is None for t in traces)

    # Case 1 extracted gold chunk ID from search_policies output
    assert "parental-leave-in#paternity-leave" in traces[0].retrieved_chunk_ids
    assert traces[0].input_tokens == 400
    assert traces[0].output_tokens == 60
    assert traces[0].cost_usd > 0

    # Case 2 executed preview on turn 1 and confirm on turn 2
    assert len(traces[1].turn_answers) == 2
    assert [tc.turn for tc in traces[1].tool_calls] == [1, 2]
    assert traces[1].tool_calls[0].args.get("confirm_token") is None
    assert traces[1].tool_calls[1].args.get("confirm_token") is not None
    assert "16.0" in traces[1].final_answer

    # Case 3 ran in its own isolated DB copy and STILL saw 19.0!
    assert "19.0" in traces[2].final_answer

    # Incremental JSONL persistence verified
    saved = [json.loads(line) for line in (out_dir / "traces.jsonl").read_text().splitlines()]
    assert [s["case_id"] for s in saved] == ["qa_demo", "tool_write_demo", "tool_isolation_demo"]
