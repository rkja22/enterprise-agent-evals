"""hr-mcp: a permission-aware HR assistant exposed as an MCP server.

Modules (you write the logic; each file's docstring describes what it does):
    retrieval.py  hybrid search (BM25 + embeddings + RRF) with permission filters
    index.py      chunk policies by heading and build the BM25 and embedding indexes
    hris.py       read/write access to the HRIS SQLite database
    auth.py       figure out who the caller is (stdio env var or HTTP bearer token)
    sessions.py   per-session copies of the seed HRIS database (for eval isolation)
    audit.py      append-only audit log of tool calls
    server.py     FastMCP server: tools, resource, prompt
"""
