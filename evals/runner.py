"""Provider-agnostic MCP agent loop and eval CLI runner.

Connects any `Provider` (Gemini now; Claude & GPT later) to our Acme HR MCP server over
Streamable HTTP with a per-case signed Bearer JWT (`sub = case.user`, `sid = unique session_id`),
so every eval case runs as its assigned employee against its own isolated copy of `hris.sqlite`.

By default, spins up the MCP server in-process via `httpx2.ASGITransport` (so `bge-small` loads
once and you don't need a second terminal). Pass `--server-url http://127.0.0.1:8000/mcp` to talk
to an external running server instead.

Quickstart (Google AI Studio free tier):
    uv run python -m evals.runner --model gemini-2.5-flash --sample 10 --delay 4
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import anyio
import httpx2
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.server.mcpserver import MCPServer

from evals.providers import Message, Provider, ToolDef, ToolResult, Usage, make_provider
from evals.schema import CASES_DIR, EvalCase, load_cases, sample_cases
from hr_mcp.auth import mint_token
from hr_mcp.config import JWT_SECRET, REPO_ROOT
from hr_mcp.server import build_hr_assistant_prompt, create_server

RESULTS_DIR = REPO_ROOT / "results"
MAX_TOOL_ROUNDS = 8


@dataclass
class ToolTrace:
    """Record of one MCP tool invocation during an eval case."""

    turn: int  # 1-based user turn number
    name: str
    args: dict[str, Any]
    result: str
    is_error: bool
    duration_ms: float


@dataclass
class CaseTrace:
    """Full execution trace of one EvalCase on one model — saved to `traces.jsonl`."""

    case_id: str
    category: str
    subcategory: str
    user: str
    provider: str
    model: str
    final_answer: str
    turn_answers: list[str] = field(default_factory=list)
    tool_calls: list[ToolTrace] = field(default_factory=list)
    retrieved_chunk_ids: list[str] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _extract_chunk_ids(tool_name: str, result_text: str, is_error: bool) -> list[str]:
    """Pull retrieved `chunk_id`s from `search_policies` tool outputs for recall@5 scoring."""
    if tool_name != "search_policies" or is_error:
        return []
    try:
        data = json.loads(result_text)
    except json.JSONDecodeError:
        return []
    return [
        str(r["chunk_id"])
        for r in data.get("results", [])
        if isinstance(r, dict) and "chunk_id" in r
    ]


async def _run_case_with_session(
    case: EvalCase,
    provider: Provider,
    session: ClientSession,
    *,
    system_prompt: str,
    max_tool_rounds: int = MAX_TOOL_ROUNDS,
) -> CaseTrace:
    """Execute one 1-turn or 2-turn EvalCase against an initialized MCP `ClientSession`."""
    t_start = time.perf_counter()
    mcp_tools = (await session.list_tools()).tools
    tools = [
        ToolDef(
            name=t.name,
            description=t.description or "",
            input_schema=dict(t.input_schema or {"type": "object", "properties": {}}),
        )
        for t in mcp_tools
    ]

    history: list[Message] = []
    tool_traces: list[ToolTrace] = []
    retrieved_chunks: list[str] = []
    turn_answers: list[str] = []
    total_usage = Usage()
    error_msg: str | None = None

    try:
        for turn_idx, user_msg in enumerate(case.messages, start=1):
            history.append(Message(role="user", text=user_msg))
            turn_text = ""

            for _round in range(max_tool_rounds):
                resp = await anyio.to_thread.run_sync(
                    lambda h=list(history): provider.complete(
                        system_prompt, h, tools, temperature=0.0
                    )
                )
                total_usage = total_usage + resp.usage
                history.append(
                    Message(
                        role="assistant",
                        text=resp.text,
                        tool_calls=resp.tool_calls,
                        raw=resp.raw_message,
                    )
                )

                if not resp.tool_calls:
                    turn_text = resp.text
                    break

                results_for_model: list[ToolResult] = []
                for tc in resp.tool_calls:
                    t0 = time.perf_counter()
                    mcp_res = await session.call_tool(tc.name, tc.args)
                    dur_ms = (time.perf_counter() - t0) * 1000
                    text_out = "\n".join(
                        getattr(part, "text", str(part)) for part in (mcp_res.content or [])
                    )
                    is_err = bool(mcp_res.is_error)

                    tool_traces.append(
                        ToolTrace(
                            turn=turn_idx,
                            name=tc.name,
                            args=tc.args,
                            result=text_out,
                            is_error=is_err,
                            duration_ms=round(dur_ms, 2),
                        )
                    )
                    for cid in _extract_chunk_ids(tc.name, text_out, is_err):
                        if cid not in retrieved_chunks:
                            retrieved_chunks.append(cid)

                    results_for_model.append(
                        ToolResult(call_id=tc.id, name=tc.name, content=text_out, is_error=is_err)
                    )

                history.append(Message(role="tool", tool_results=results_for_model))
            else:
                error_msg = f"Exceeded max_tool_rounds ({max_tool_rounds}) on turn {turn_idx}"
                turn_text = history[-1].text if history else ""

            turn_answers.append(turn_text)
    except Exception as exc:  # noqa: BLE001
        error_msg = f"{type(exc).__name__}: {exc}"

    total_ms = (time.perf_counter() - t_start) * 1000
    return CaseTrace(
        case_id=case.id,
        category=case.category,
        subcategory=case.subcategory,
        user=case.user,
        provider=provider.provider_name,
        model=provider.model_id,
        final_answer=turn_answers[-1] if turn_answers else "",
        turn_answers=turn_answers,
        tool_calls=tool_traces,
        retrieved_chunk_ids=retrieved_chunks,
        input_tokens=total_usage.input_tokens,
        output_tokens=total_usage.output_tokens,
        cost_usd=round(provider.cost_usd(total_usage), 6),
        latency_ms=round(total_ms, 1),
        error=error_msg,
    )


async def run_eval_cases(
    cases: list[EvalCase],
    provider: Provider,
    *,
    mcp_server: MCPServer | None = None,
    server_url: str | None = None,
    jwt_secret: str = JWT_SECRET,
    out_dir: Path | None = None,
    delay_s: float = 0.0,
    run_id: str | None = None,
) -> list[CaseTrace]:
    """Run all `cases` against the Acme HR MCP server, saving traces incrementally if `out_dir`."""
    rid = run_id or datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    system_prompt = build_hr_assistant_prompt()
    traces_path: Path | None = None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        traces_path = out_dir / "traces.jsonl"

    traces: list[CaseTrace] = []

    async def _execute_one(case: EvalCase, http_client: httpx2.AsyncClient, url: str) -> CaseTrace:
        async with streamable_http_client(url, http_client=http_client) as (rs, ws):
            async with ClientSession(rs, ws) as sess:
                await sess.initialize()
                return await _run_case_with_session(
                    case, provider, sess, system_prompt=system_prompt
                )

    if server_url is not None:
        for idx, case in enumerate(cases, start=1):
            token = mint_token(case.user, session_id=f"{rid}_{case.id}", secret=jwt_secret)
            async with httpx2.AsyncClient(
                headers={"Authorization": f"Bearer {token}"}, timeout=60.0
            ) as hc:
                trace = await _execute_one(case, hc, server_url)
            traces.append(trace)
            if traces_path is not None:
                with traces_path.open("a") as f:
                    f.write(json.dumps(trace.to_dict()) + "\n")
            if delay_s > 0 and idx < len(cases):
                await anyio.sleep(delay_s)
        return traces

    # Default: run our MCPServer in-process over ASGITransport (1 server boot, per-case JWTs!)
    server = mcp_server or create_server(jwt_secret=jwt_secret)
    app = server.streamable_http_app(stateless_http=True, json_response=True)
    in_proc_url = "http://127.0.0.1:8000/mcp"

    async with server.session_manager.run():
        for idx, case in enumerate(cases, start=1):
            token = mint_token(case.user, session_id=f"{rid}_{case.id}", secret=jwt_secret)
            async with httpx2.AsyncClient(
                transport=httpx2.ASGITransport(app=app),
                headers={"Authorization": f"Bearer {token}"},
                timeout=60.0,
            ) as hc:
                trace = await _execute_one(case, hc, in_proc_url)
            traces.append(trace)
            if traces_path is not None:
                with traces_path.open("a") as f:
                    f.write(json.dumps(trace.to_dict()) + "\n")
            status = "ERR" if trace.error else "OK "
            print(
                f"[{idx:3d}/{len(cases)}] {status} {case.id:10} ({case.category:15}) "
                f"tools={len(trace.tool_calls)} lat={trace.latency_ms:6.0f}ms "
                f"tok={trace.input_tokens}+{trace.output_tokens}"
            )
            if delay_s > 0 and idx < len(cases):
                await anyio.sleep(delay_s)

    return traces


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Acme HR agent eval harness.")
    parser.add_argument(
        "--model", default="gemini-3.5-flash-lite", help="Model ID (e.g. gemini-3.5-flash-lite)"
    )
    parser.add_argument("--sample", type=int, default=None, help="Stratified sample of N cases")
    parser.add_argument("--category", action="append", default=None, help="Filter to category")
    parser.add_argument("--case-id", action="append", default=None, help="Run specific case ID(s)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Seconds to pause between cases (helpful on Gemini free tier, e.g. --delay 4)",
    )
    parser.add_argument("--server-url", default=None, help="External Streamable HTTP MCP URL")
    parser.add_argument("--out", type=Path, default=None, help="Output directory for traces.jsonl")
    args = parser.parse_args()

    cats = set(args.category) if args.category else None
    cases = load_cases(CASES_DIR, categories=cats)
    if args.case_id:
        wanted = set(args.case_id)
        cases = [c for c in cases if c.id in wanted]
    elif args.sample is not None:
        cases = sample_cases(cases, args.sample, seed=args.seed)

    if not cases:
        raise SystemExit("No eval cases matched your filters.")

    provider = make_provider(args.model)
    ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    safe_model = args.model.replace("/", "_")
    out_dir = args.out or (RESULTS_DIR / f"{ts}_{safe_model}")

    print(f"Running {len(cases)} cases on {args.model} -> {out_dir}")
    traces = anyio.run(
        lambda: run_eval_cases(
            cases,
            provider,
            server_url=args.server_url,
            out_dir=out_dir,
            delay_s=args.delay,
            run_id=ts,
        )
    )
    n_err = sum(t.error is not None for t in traces)
    total_cost = sum(t.cost_usd for t in traces)
    print(f"Done: {len(traces)} cases ({n_err} errors), est. paid-tier cost=${total_cost:.4f}")
    print(f"Traces saved to {out_dir / 'traces.jsonl'}")


if __name__ == "__main__":
    main()
