"""Tests for SessionManager (per-session DB isolation) and AuditLogger."""

import json
import sqlite3
from pathlib import Path

import pytest

from hr_mcp.audit import AuditLogger
from hr_mcp.config import SEED_DB_PATH
from hr_mcp.sessions import SessionManager


def test_session_manager_isolates_writes(tmp_path: Path):
    mgr = SessionManager(seed_db=SEED_DB_PATH, sessions_dir=tmp_path / "sessions")
    db_a = mgr.db_path("case_001")
    db_b = mgr.db_path("case_002")

    assert db_a != db_b
    assert db_a.exists() and db_b.exists()
    # Calling db_path again returns the exact same file without overwriting
    assert mgr.db_path("case_001") == db_a

    # Mutate session A and verify session B and the seed DB stay untouched
    con_a = sqlite3.connect(db_a)
    con_a.execute("DELETE FROM leave_requests WHERE employee_id = 'E0001'")
    con_a.commit()
    con_a.close()

    count_a = sqlite3.connect(db_a).execute(
        "SELECT COUNT(*) FROM leave_requests WHERE employee_id = 'E0001'"
    ).fetchone()[0]
    count_b = sqlite3.connect(db_b).execute(
        "SELECT COUNT(*) FROM leave_requests WHERE employee_id = 'E0001'"
    ).fetchone()[0]
    assert count_a == 0
    assert count_b == 3

    assert mgr.cleanup_all() == 2
    assert not db_a.exists()


def test_session_manager_rejects_path_traversal(tmp_path: Path):
    mgr = SessionManager(seed_db=SEED_DB_PATH, sessions_dir=tmp_path / "sessions")
    for bad in ("../escape", "a/b", "foo bar", ""):
        if bad == "":
            # Empty/None falls back to "default"
            assert mgr.db_path(bad).name == "default.sqlite"
        else:
            with pytest.raises(ValueError):
                mgr.db_path(bad)


def test_audit_logger_appends_jsonl_and_redacts_tokens(tmp_path: Path):
    log_path = tmp_path / "logs" / "audit.jsonl"
    logger = AuditLogger(log_path)

    e1 = logger.log(
        employee_id="E0001",
        session_id="case_001",
        tool="apply_leave",
        args={"leave_type": "annual", "confirm_token": "super-secret-jwt"},
        outcome="ok",
        duration_ms=12.345,
    )
    logger.log(
        employee_id="E0008",
        session_id="case_002",
        tool="apply_leave",
        args={"leave_type": "annual"},
        outcome="rejected",
        error="Insufficient balance",
    )

    assert e1["args"]["confirm_token"] == "<redacted>"
    assert e1["duration_ms"] == 12.35

    lines = [json.loads(line) for line in log_path.read_text().splitlines()]
    assert len(lines) == 2
    assert lines[0]["tool"] == "apply_leave"
    assert lines[0]["args"]["confirm_token"] == "<redacted>"
    assert lines[1]["outcome"] == "rejected"
    assert lines[1]["error"] == "Insufficient balance"
