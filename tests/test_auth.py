"""Tests for hr_mcp/auth.py (caller_from_token and caller_from_env)."""

import shutil
from pathlib import Path

import pytest

from hr_mcp.auth import AuthError, caller_from_env, caller_from_token, mint_token
from hr_mcp.config import SEED_DB_PATH
from hr_mcp.hris import HRIS

TEST_SECRET = "auth-test-secret-key-at-least-32-bytes!"
WRONG_SECRET = "wrong-secret-key-at-least-32-bytes-long!"


@pytest.fixture
def hris(tmp_path: Path) -> HRIS:
    db = tmp_path / "hris.sqlite"
    shutil.copy2(SEED_DB_PATH, db)
    return HRIS(db, secret=TEST_SECRET)


def test_caller_from_token_valid_and_bearer_prefix(hris: HRIS):
    tok = mint_token("E0001", session_id="eval_case_42", secret=TEST_SECRET)
    ctx = caller_from_token(f"Bearer {tok}", hris, secret=TEST_SECRET)
    assert ctx.caller.employee_id == "E0001"
    assert ctx.caller.country == "IN"
    assert ctx.caller.grade == "L2"
    assert ctx.session_id == "eval_case_42"

    # Also works without the "Bearer " prefix
    ctx2 = caller_from_token(tok, hris, secret=TEST_SECRET)
    assert ctx2 == ctx


def test_caller_from_token_rejects_bad_expired_and_unknown(hris: HRIS):
    # Wrong signing secret
    bad_sig = mint_token("E0001", secret=WRONG_SECRET)
    with pytest.raises(AuthError):
        caller_from_token(bad_sig, hris, secret=TEST_SECRET)

    # Expired token
    expired = mint_token("E0001", secret=TEST_SECRET, ttl_seconds=-10)
    with pytest.raises(AuthError):
        caller_from_token(expired, hris, secret=TEST_SECRET)

    # Unknown employee ID
    ghost = mint_token("E9999", secret=TEST_SECRET)
    with pytest.raises(AuthError):
        caller_from_token(ghost, hris, secret=TEST_SECRET)

    # Empty token
    with pytest.raises(AuthError):
        caller_from_token("", hris, secret=TEST_SECRET)


def test_caller_from_env(hris: HRIS, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("HR_EMPLOYEE_ID", "E0003")
    ctx = caller_from_env(hris)
    assert ctx.caller.employee_id == "E0003"
    assert ctx.caller.grade == "L6"
    assert ctx.session_id == "stdio"

    monkeypatch.delenv("HR_EMPLOYEE_ID")
    with pytest.raises(AuthError):
        caller_from_env(hris)

    monkeypatch.setenv("HR_EMPLOYEE_ID", "E9999")
    with pytest.raises(AuthError):
        caller_from_env(hris)
