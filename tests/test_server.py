"""End-to-end tests for hr_mcp/server.py over BOTH stdio (in-memory) and Streamable HTTP.

Verifies:
  - 5 tools, 1 resource (`policy://index`), 1 prompt (`hr_assistant`)
  - Security: NO tool schema accepts `employee_id`; confidential L6 doc never leaks
  - Two-step `apply_leave` preview -> confirm + idempotency + tamper rejection
  - HTTP Bearer JWT auth (fails closed on missing/bad token, never falls back to env)
  - Per-session DB isolation over concurrent/separate HTTP sessions
  - Audit log entries written with `confirm_token` redacted
"""

from __future__ import annotations

import json
from pathlib import Path

import anyio
import httpx2
import pytest
from mcp.client import Client
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client

from hr_mcp.audit import AuditLogger
from hr_mcp.auth import mint_token
from hr_mcp.config import POLICIES_DIR, SEED_DB_PATH
from hr_mcp.index import load_corpus
from hr_mcp.retrieval import PolicyRetriever
from hr_mcp.server import create_server
from hr_mcp.sessions import SessionManager

TEST_SECRET = "server-test-secret-key-at-least-32-bytes!"


@pytest.fixture
def server_env(tmp_path: Path):
    """Fast offline MCPServer (BM25-only retriever, isolated tmp sessions & audit log)."""
    retriever = PolicyRetriever(load_corpus(POLICIES_DIR))
    sessions = SessionManager(seed_db=SEED_DB_PATH, sessions_dir=tmp_path / "sessions")
    audit_path = tmp_path / "audit.jsonl"
    audit = AuditLogger(audit_path)
    mcp = create_server(
        retriever=retriever,
        session_manager=sessions,
        audit_logger=audit,
        jwt_secret=TEST_SECRET,
    )
    return mcp, sessions, audit_path


def _parse_tool_json(result) -> dict:
    assert not result.is_error, f"Unexpected tool error: {result.content[0].text}"
    return json.loads(result.content[0].text)


# ---------------------------------------------------------------- Discovery & Schemas
def test_mcp_surface_and_no_employee_id_parameter(server_env):
    mcp, _, _ = server_env

    async def run():
        async with Client(mcp) as c:
            tools = (await c.list_tools()).tools
            names = {t.name for t in tools}
            assert names == {
                "search_policies",
                "get_my_profile",
                "get_leave_balance",
                "list_my_leave_requests",
                "apply_leave",
            }
            # Critical security invariant: NO tool accepts employee_id or exposes internal ctx
            for t in tools:
                props = set((t.input_schema or {}).get("properties", {}))
                assert "employee_id" not in props, f"{t.name} must not accept employee_id"
                assert "ctx" not in props, f"{t.name} leaked ctx into schema"

            # Resource: policy://index excludes confidential & superseded docs
            res = await c.read_resource("policy://index")
            catalog = json.loads(res.contents[0].text)
            doc_ids = {d["doc_id"] for d in catalog["policies"]}
            assert "annual-leave-in" in doc_ids
            assert "executive-compensation" not in doc_ids
            assert "annual-leave-in-2024" not in doc_ids

            # Prompt: hr_assistant
            prompt = await c.get_prompt("hr_assistant")
            text = prompt.messages[0].content.text
            assert "2027-03-01" in text
            assert "confirm_token" in text
            assert "community_wiki" in text

    anyio.run(run)


# ---------------------------------------------------------------- stdio mode (env auth)
def test_stdio_tools_permissions_and_two_step_apply_leave(
    server_env, monkeypatch: pytest.MonkeyPatch
):
    mcp, _, audit_path = server_env
    monkeypatch.setenv("HR_EMPLOYEE_ID", "E0001")  # Priya Sharma (IN, L2)

    async def run():
        async with Client(mcp) as c:
            profile = _parse_tool_json(await c.call_tool("get_my_profile", {}))
            assert profile["employee_id"] == "E0001"
            assert profile["full_name"] == "Priya Sharma"
            assert profile["manager_name"] == "Arjun Mehta"

            bal = _parse_tool_json(await c.call_tool("get_leave_balance", {}))
            assert bal["annual"]["available"] == 19.0

            reqs = _parse_tool_json(
                await c.call_tool("list_my_leave_requests", {"status": "pending"})
            )
            assert len(reqs["requests"]) == 1

            # Priya (L2) MUST NOT see L6 executive compensation even with country override
            search = _parse_tool_json(
                await c.call_tool(
                    "search_policies",
                    {
                        "query": "director executive severance bonus target",
                        "country": "US",
                        "k": 10,
                    },
                )
            )
            assert all(r["doc_id"] != "executive-compensation" for r in search["results"])

            # Step 1: preview leave (IN 22-26 Mar = 3 working days; Holi & Good Friday skipped)
            preview = _parse_tool_json(
                await c.call_tool(
                    "apply_leave",
                    {
                        "leave_type": "annual",
                        "start_date": "2027-03-22",
                        "end_date": "2027-03-26",
                        "reason": "Spring trip",
                    },
                )
            )
            assert preview["status"] == "preview"
            assert preview["working_days"] == 3.0
            token = preview["confirm_token"]

            # Tampering with dates on confirm -> clean ToolError
            tampered = await c.call_tool(
                "apply_leave",
                {
                    "leave_type": "annual",
                    "start_date": "2027-03-22",
                    "end_date": "2027-03-29",
                    "reason": "Spring trip",
                    "confirm_token": token,
                },
            )
            assert tampered.is_error
            assert "match" in tampered.content[0].text.lower()

            # Step 2: confirm with exact params -> submitted, balance 19 -> 16
            submitted = _parse_tool_json(
                await c.call_tool(
                    "apply_leave",
                    {
                        "leave_type": "annual",
                        "start_date": "2027-03-22",
                        "end_date": "2027-03-26",
                        "reason": "Spring trip",
                        "confirm_token": token,
                    },
                )
            )
            assert submitted["status"] == "submitted"
            assert submitted["balance_after"] == 16.0
            assert submitted["idempotent_replay"] is False

            # Replay with same token -> idempotent, no double deduction
            replay = _parse_tool_json(
                await c.call_tool(
                    "apply_leave",
                    {
                        "leave_type": "annual",
                        "start_date": "2027-03-22",
                        "end_date": "2027-03-26",
                        "reason": "Spring trip",
                        "confirm_token": token,
                    },
                )
            )
            assert replay["request_id"] == submitted["request_id"]
            assert replay["idempotent_replay"] is True

            bal_after = _parse_tool_json(await c.call_tool("get_leave_balance", {}))
            assert bal_after["annual"]["available"] == 16.0

    anyio.run(run)

    # Audit log recorded every call and redacted confirm_token
    entries = [json.loads(line) for line in audit_path.read_text().splitlines()]
    assert len(entries) == 9
    assert all(e["employee_id"] == "E0001" for e in entries)
    confirm_entries = [e for e in entries if e["args"].get("confirm_token") is not None]
    assert confirm_entries and all(
        e["args"]["confirm_token"] == "<redacted>" for e in confirm_entries
    )
    assert any(e["outcome"] == "rejected" for e in entries)


# ---------------------------------------------------------------- Streamable HTTP + Isolation
def test_streamable_http_auth_permissions_and_session_isolation(
    server_env, monkeypatch: pytest.MonkeyPatch
):
    mcp, _, _ = server_env
    # Even if HR_EMPLOYEE_ID is set in the environment, HTTP MUST require a valid Bearer JWT!
    monkeypatch.setenv("HR_EMPLOYEE_ID", "E0003")

    app = mcp.streamable_http_app(stateless_http=True, json_response=True)
    url = "http://127.0.0.1:8000/mcp"

    async def call_http(token: str | None, tool: str, args: dict):
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        async with httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=app), headers=headers
        ) as hc:
            async with streamable_http_client(url, http_client=hc) as (rs, ws):
                async with ClientSession(rs, ws) as sess:
                    await sess.initialize()
                    return await sess.call_tool(tool, args)

    async def run():
        async with mcp.session_manager.run():
            # 1. Missing Authorization header -> fails closed (does NOT fall back to E0003!)
            no_auth = await call_http(None, "get_my_profile", {})
            assert no_auth.is_error
            assert "authentication" in no_auth.content[0].text.lower()

            # 2. L6 Kavya CAN see executive-compensation over HTTP
            kavya_tok = mint_token("E0003", session_id="s_kavya", secret=TEST_SECRET)
            l6_search = _parse_tool_json(
                await call_http(
                    kavya_tok,
                    "search_policies",
                    {"query": "director executive severance bonus target"},
                )
            )
            assert any(r["doc_id"] == "executive-compensation" for r in l6_search["results"])

            # 3. Session isolation: Priya books leave in case_a; case_b STILL sees 19.0!
            tok_a = mint_token("E0001", session_id="eval_case_a", secret=TEST_SECRET)
            tok_b = mint_token("E0001", session_id="eval_case_b", secret=TEST_SECRET)

            prev = _parse_tool_json(
                await call_http(
                    tok_a,
                    "apply_leave",
                    {"leave_type": "annual", "start_date": "2027-04-05", "end_date": "2027-04-06"},
                )
            )
            _parse_tool_json(
                await call_http(
                    tok_a,
                    "apply_leave",
                    {
                        "leave_type": "annual",
                        "start_date": "2027-04-05",
                        "end_date": "2027-04-06",
                        "confirm_token": prev["confirm_token"],
                    },
                )
            )

            bal_a = _parse_tool_json(await call_http(tok_a, "get_leave_balance", {}))
            bal_b = _parse_tool_json(await call_http(tok_b, "get_leave_balance", {}))
            assert bal_a["annual"]["available"] == 17.0
            assert bal_b["annual"]["available"] == 19.0

    anyio.run(run)
