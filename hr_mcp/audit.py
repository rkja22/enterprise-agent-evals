"""Append-only JSONL audit log of every MCP tool call.

Every read and write records who called what, with which arguments (redacting tokens),
and whether it succeeded or was rejected.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from hr_mcp.config import AUDIT_LOG_PATH

_REDACTED_KEYS = {"confirm_token", "token", "authorization", "secret"}


def _sanitize(args: dict[str, Any]) -> dict[str, Any]:
    return {
        k: ("<redacted>" if k.lower() in _REDACTED_KEYS else v)
        for k, v in args.items()
    }


class AuditLogger:
    """Appends structured JSONL audit records to `log_path`."""

    def __init__(self, log_path: Path = AUDIT_LOG_PATH):
        self.log_path = log_path

    def log(
        self,
        *,
        employee_id: str,
        session_id: str | None,
        tool: str,
        args: dict[str, Any],
        outcome: str,
        error: str | None = None,
        duration_ms: float | None = None,
    ) -> dict[str, Any]:
        """Write one audit entry and return it."""
        entry: dict[str, Any] = {
            "ts": datetime.now(UTC).isoformat(),
            "employee_id": employee_id,
            "session_id": session_id,
            "tool": tool,
            "args": _sanitize(args),
            "outcome": outcome,
        }
        if error is not None:
            entry["error"] = error
        if duration_ms is not None:
            entry["duration_ms"] = round(duration_ms, 2)

        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a") as f:
            f.write(json.dumps(entry) + "\n")
        return entry
