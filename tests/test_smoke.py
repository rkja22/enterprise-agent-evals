"""Smoke test: the packages import and the key dependencies are installed."""


def test_packages_import():
    import evals  # noqa: F401
    import hr_mcp  # noqa: F401
    from hr_mcp import config

    assert config.POLICIES_DIR.name == "policies"
    assert len(config.GRADES) == 6


def test_core_deps_import():
    import jwt  # noqa: F401
    import numpy  # noqa: F401
    import rank_bm25  # noqa: F401
    import yaml  # noqa: F401
    from mcp.server.mcpserver import MCPServer  # noqa: F401  (FastMCP was renamed in mcp 2.x)
