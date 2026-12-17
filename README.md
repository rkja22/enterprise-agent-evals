# enterprise-agent-evals

A permission-aware HR assistant for a fictional company (Acme Corp), exposed as an **MCP server**, plus an **eval harness** that measures correctness, faithfulness, tool use and safety across Claude, GPT and Gemini, with cost and latency.

> 🚧 Work in progress. A full architecture doc, security model and results will go here.

## Quickstart
```bash
uv sync --all-groups
uv run pytest
```
