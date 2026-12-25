"""Tests for hr_mcp/hris.py (TODOs A-E).

Each test gets its own fresh throwaway copy of data/hris.sqlite so writes never leak.
Simulated today is Monday 2027-03-01 (matches data/PERSONAS.md).
"""

import shutil
from datetime import date
from pathlib import Path

import pytest

from hr_mcp.config import SEED_DB_PATH, SIMULATED_TODAY
from hr_mcp.hris import HRIS, ConfirmTokenError, LeaveValidationError


@pytest.fixture
def hris(tmp_path: Path) -> HRIS:
    db_copy = tmp_path / "hris.sqlite"
    shutil.copy2(SEED_DB_PATH, db_copy)
    return HRIS(db_copy, today=SIMULATED_TODAY, secret="test-secret-key-at-least-32-bytes!!")


# ---------------------------------------------------------------- TODO A: profile
def test_profile_found_with_manager(hris: HRIS):
    p = hris.get_profile("E0001")
    assert p is not None
    assert p["full_name"] == "Priya Sharma"
    assert p["country"] == "IN"
    assert p["grade"] == "L2"
    assert p["manager_id"] == "E0002"
    assert p["manager_name"] == "Arjun Mehta"


def test_profile_top_of_org_and_missing(hris: HRIS):
    coo = hris.get_profile("E0011")
    assert coo is not None
    assert coo["manager_id"] is None
    assert coo["manager_name"] is None
    assert hris.get_profile("E9999") is None


# ---------------------------------------------------------------- TODO B: balance
def test_balance_matches_personas(hris: HRIS):
    # Matches data/PERSONAS.md exactly
    priya = hris.get_leave_balance("E0001")
    assert priya["year"] == 2027
    assert priya["annual"] == {"ledger": 22.0, "pending": 3.0, "available": 19.0}
    assert priya["sick"] == {"ledger": 11.0, "pending": 0.0, "available": 11.0}

    marcus = hris.get_leave_balance("E0008")
    assert marcus["annual"] == {"ledger": 2.0, "pending": 2.0, "available": 0.0}
    assert marcus["sick"]["available"] == 10.0

    siti = hris.get_leave_balance("E0012")
    assert siti["annual"]["available"] == 20.5

    with pytest.raises(ValueError):
        hris.get_leave_balance("E9999")


# ---------------------------------------------------------------- TODO C: list_requests
def test_list_requests_all_and_filtered(hris: HRIS):
    all_reqs = hris.list_leave_requests("E0001")
    assert len(all_reqs) == 3
    # Sorted newest start_date first
    assert [r["start_date"] for r in all_reqs] == ["2027-03-15", "2027-02-03", "2027-01-11"]

    pending = hris.list_leave_requests("E0001", status="pending")
    assert len(pending) == 1
    assert pending[0]["start_date"] == "2027-03-15"

    with pytest.raises(ValueError):
        hris.list_leave_requests("E0001", status="bogus")


# ---------------------------------------------------------------- TODO D: working_days
def test_working_days_skips_weekends_and_country_holidays(hris: HRIS):
    # IN 22-26 Mar 2027: Mon 22 is Holi, Fri 26 is Good Friday -> 3 working days!
    assert hris.count_working_days("IN", date(2027, 3, 22), date(2027, 3, 26)) == 3.0
    # Same week in US has no holidays -> 5 working days
    assert hris.count_working_days("US", date(2027, 3, 22), date(2027, 3, 26)) == 5.0
    # Weekend only -> 0 working days
    assert hris.count_working_days("IN", date(2027, 3, 6), date(2027, 3, 7)) == 0.0


def test_working_days_half_day_and_errors(hris: HRIS):
    assert hris.count_working_days("IN", date(2027, 3, 18), date(2027, 3, 18), half_day="pm") == 0.5
    # Half day on a holiday (Holi) or multi-day or reversed range -> error
    with pytest.raises(LeaveValidationError):
        hris.count_working_days("IN", date(2027, 3, 22), date(2027, 3, 22), half_day="am")
    with pytest.raises(LeaveValidationError):
        hris.count_working_days("IN", date(2027, 3, 18), date(2027, 3, 19), half_day="am")
    with pytest.raises(LeaveValidationError):
        hris.count_working_days("IN", date(2027, 3, 20), date(2027, 3, 18))


# ---------------------------------------------------------------- TODO E: apply_leave
def test_apply_leave_preview_then_confirm_and_idempotency(hris: HRIS):
    # Priya (IN) books 22-26 Mar 2027 (3 working days; Holi & Good Friday skipped; >5d notice)
    preview = hris.preview_leave(
        "E0001", "annual", "2027-03-22", "2027-03-26", reason="Spring trip"
    )
    assert preview["status"] == "preview"
    assert preview["working_days"] == 3.0
    assert preview["balance_before"] == 19.0
    assert preview["balance_after"] == 16.0
    assert preview["approver_id"] == "E0002"
    token = preview["confirm_token"]

    # Preview MUST NOT mutate the DB
    assert hris.get_leave_balance("E0001")["annual"]["available"] == 19.0

    # Confirm writes exactly one pending request and reduces available balance
    res = hris.confirm_leave(
        "E0001", "annual", "2027-03-22", "2027-03-26", token, reason="Spring trip"
    )
    assert res["status"] == "submitted"
    assert res["idempotent_replay"] is False
    assert res["working_days"] == 3.0
    assert res["balance_after"] == 16.0
    assert hris.get_leave_balance("E0001")["annual"]["available"] == 16.0

    # Replaying confirm with the SAME token is idempotent (no duplicate row, same request_id!)
    replay = hris.confirm_leave(
        "E0001", "annual", "2027-03-22", "2027-03-26", token, reason="Spring trip"
    )
    assert replay["request_id"] == res["request_id"]
    assert replay["idempotent_replay"] is True
    assert hris.get_leave_balance("E0001")["annual"]["available"] == 16.0


def test_apply_leave_token_binding_security(hris: HRIS):
    preview = hris.preview_leave("E0001", "annual", "2027-04-05", "2027-04-06")
    token = preview["confirm_token"]

    # Tampering with dates -> rejected
    with pytest.raises(ConfirmTokenError):
        hris.confirm_leave("E0001", "annual", "2027-04-05", "2027-04-09", token)

    # Another employee trying to use Priya's token -> rejected
    with pytest.raises(ConfirmTokenError):
        hris.confirm_leave("E0002", "annual", "2027-04-05", "2027-04-06", token)

    # Garbage token -> rejected
    with pytest.raises(ConfirmTokenError):
        hris.confirm_leave("E0001", "annual", "2027-04-05", "2027-04-06", "not-a-jwt")


def test_apply_leave_business_rules(hris: HRIS):
    # 1. Non-self-service leave types -> HRBP error
    with pytest.raises(LeaveValidationError, match="HRBP"):
        hris.preview_leave("E0001", "parental", "2027-04-05", "2027-04-09")

    # 2. Insufficient balance: Marcus (E0008) has 0.0 annual available
    with pytest.raises(LeaveValidationError, match="(?i)balance|insufficient"):
        hris.preview_leave("E0008", "annual", "2027-04-05", "2027-04-05")

    # 3. Annual leave cannot be backdated (today = 2027-03-01)
    with pytest.raises(LeaveValidationError, match="(?i)backdat|past"):
        hris.preview_leave("E0001", "annual", "2027-02-26", "2027-02-26")

    # 4. Sick leave CAN be backdated up to 7 calendar days (2027-02-24 is 5 days ago -> OK)
    ok_sick = hris.preview_leave("E0001", "sick", "2027-02-24", "2027-02-24")
    assert ok_sick["working_days"] == 1.0
    # 8 calendar days ago (2027-02-21 / 2027-02-19) -> rejected
    with pytest.raises(LeaveValidationError, match="(?i)7|backdat"):
        hris.preview_leave("E0001", "sick", "2027-02-19", "2027-02-19")

    # 5. Advance notice: annual > 2 working days needs >= 5 working days notice
    # Today = Mon 2027-03-01. Starting Thu 2027-03-04 for 3 days has only 3 days' notice -> fail
    with pytest.raises(LeaveValidationError, match="(?i)notice|5"):
        hris.preview_leave("E0001", "annual", "2027-03-04", "2027-03-08")
    # Short annual leave (<= 2 working days) does NOT need 5 days' notice -> OK
    short = hris.preview_leave("E0001", "annual", "2027-03-04", "2027-03-05")
    assert short["working_days"] == 2.0

    # 6. Max 15 consecutive working days
    with pytest.raises(LeaveValidationError, match="(?i)15|HRBP|Director"):
        hris.preview_leave("E0002", "annual", "2027-04-05", "2027-04-30")

    # 7. Overlapping request: Priya already has pending 2027-03-15..2027-03-17
    with pytest.raises(LeaveValidationError, match="(?i)overlap"):
        hris.preview_leave("E0001", "annual", "2027-03-16", "2027-03-18")
