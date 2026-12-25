"""HRIS access layer over SQLite: profiles, leave balances, history, and two-step apply_leave.

All Acme Corp leave rules come from `data/acme_facts.yaml`:
  - Working days: Mon-Fri, excluding the employee's country holidays (`holidays` table).
  - Self-service leave types: `annual` and `sick` only (parental/bereavement/unpaid -> HRBP).
  - Balance formula:
        available = SUM(leave_ledger.delta_days for employee/year/type)
                  - SUM(leave_requests.working_days WHERE status = 'pending')
  - Backdating: annual = 0 days (start >= today); sick = up to 7 calendar days before today.
  - Max consecutive working days: 15 (longer requires Director L6 approval via HRBP).
  - Advance notice: annual leave > 2 working days needs >= 5 working days' notice before start.
  - No negative balances, no overlapping pending/approved requests.
  - Write safety: `preview_leave` returns a signed confirm token bound to (employee + params + TTL);
    `confirm_leave` verifies it and uses the token's `jti` as an idempotency key.

Work through TODOs A-E in order:
    uv run pytest tests/test_hris.py -k profile         # TODO A
    uv run pytest tests/test_hris.py -k balance         # TODO B
    uv run pytest tests/test_hris.py -k list_requests   # TODO C
    uv run pytest tests/test_hris.py -k working_days    # TODO D
    uv run pytest tests/test_hris.py -k apply_leave     # TODO E
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
import uuid
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import jwt

from hr_mcp.config import JWT_SECRET, SEED_DB_PATH, SIMULATED_TODAY

SELF_SERVICE_TYPES = {"annual", "sick"}
HRBP_TYPES = {"parental", "bereavement", "unpaid"}
MAX_CONSECUTIVE_DAYS = 15
ADVANCE_NOTICE_DAYS = 5
SICK_BACKDATE_DAYS = 7


class LeaveValidationError(ValueError):
    """Raised when a leave request violates an Acme Corp leave rule."""


class ConfirmTokenError(ValueError):
    """Raised when a preview confirm token is invalid, expired, or mismatched."""


def _param_hash(
    leave_type: str,
    start_date: str,
    end_date: str,
    half_day: str | None,
    reason: str | None,
) -> str:
    """Stable hash of request parameters so a confirm token cannot be reused for different dates."""
    raw = json.dumps(
        [leave_type, start_date, end_date, half_day, reason or ""],
        separators=(",", ":"),
    )
    return hashlib.sha256(raw.encode()).hexdigest()[:24]


class HRIS:
    """Read/write wrapper around one Acme Corp HRIS SQLite file."""

    def __init__(
        self,
        db_path: Path = SEED_DB_PATH,
        *,
        today: date = SIMULATED_TODAY,
        secret: str = JWT_SECRET,
    ):
        self.db_path = Path(db_path)
        self.today = today
        self.secret = secret

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.db_path)
        con.row_factory = sqlite3.Row
        return con

    def _holidays(self, con: sqlite3.Connection, country: str) -> set[date]:
        rows = con.execute(
            "SELECT holiday_date FROM holidays WHERE country = ?", (country,)
        ).fetchall()
        return {date.fromisoformat(r["holiday_date"]) for r in rows}

    def _sign_confirm_token(
        self, employee_id: str, payload_hash: str, *, ttl_seconds: int = 600
    ) -> str:
        """Mint a short-lived token bound to employee + request params, carrying a unique jti."""
        payload = {
            "sub": employee_id,
            "ph": payload_hash,
            "jti": uuid.uuid4().hex,
            "exp": int(time.time()) + ttl_seconds,
        }
        return jwt.encode(payload, self.secret, algorithm="HS256")

    def _verify_confirm_token(
        self, token: str, employee_id: str, payload_hash: str
    ) -> str:
        """Verify token signature/TTL/owner/params and return its `jti` (the idempotency key)."""
        try:
            claims = jwt.decode(token, self.secret, algorithms=["HS256"])
        except jwt.PyJWTError as exc:
            raise ConfirmTokenError(f"Invalid or expired confirm token: {exc}") from exc
        if claims.get("sub") != employee_id:
            raise ConfirmTokenError("Confirm token belongs to a different employee")
        if claims.get("ph") != payload_hash:
            raise ConfirmTokenError("Confirm token does not match the requested leave details")
        jti = claims.get("jti")
        if not jti:
            raise ConfirmTokenError("Confirm token missing idempotency id")
        return str(jti)

    # ----------------------------------------------------------------------- TODO A
    def get_profile(self, employee_id: str) -> dict[str, Any] | None:
        """Return one employee's profile dict (including `manager_name`), or None if not found.

        Hint:
          SELECT e.*, m.full_name AS manager_name
          FROM employees e
          LEFT JOIN employees m ON e.manager_id = m.employee_id
          WHERE e.employee_id = ?
        Return `dict(row)` if found, else `None`.
        """
        with self._connect() as con:
            row = con.execute(
                """
                SELECT e.*, m.full_name AS manager_name
                FROM employees e
                LEFT JOIN employees m ON e.manager_id = m.employee_id
                WHERE e.employee_id = ?
                """,
                (employee_id,),
            ).fetchone()
            return dict(row) if row else None

    # ----------------------------------------------------------------------- TODO B
    def get_leave_balance(self, employee_id: str, year: int | None = None) -> dict[str, Any]:
        """Return leave balances for `annual` and `sick` for `year` (default: self.today.year)."""
        if self.get_profile(employee_id) is None:
            raise ValueError(f"Employee {employee_id} not found")
        target_year = year if year is not None else self.today.year
        out: dict[str, Any] = {"employee_id": employee_id, "year": target_year}
        with self._connect() as con:
            for lt in ("annual", "sick"):
                ledger = float(
                    con.execute(
                        "SELECT COALESCE(SUM(delta_days), 0.0) FROM leave_ledger "
                        "WHERE employee_id = ? AND leave_year = ? AND leave_type = ?",
                        (employee_id, target_year, lt),
                    ).fetchone()[0]
                )
                pending = float(
                    con.execute(
                        "SELECT COALESCE(SUM(working_days), 0.0) FROM leave_requests "
                        "WHERE employee_id = ? AND leave_type = ? AND status = 'pending' "
                        "AND substr(start_date, 1, 4) = ?",
                        (employee_id, lt, str(target_year)),
                    ).fetchone()[0]
                )
                out[lt] = {"ledger": ledger, "pending": pending, "available": ledger - pending}
        return out

    # ----------------------------------------------------------------------- TODO C
    def list_leave_requests(
        self, employee_id: str, *, status: str | None = None
    ) -> list[dict[str, Any]]:
        """Return this employee's leave requests, newest `start_date` first."""
        valid_statuses = {"pending", "approved", "rejected", "cancelled"}
        if status is not None and status not in valid_statuses:
            raise ValueError(f"Invalid status: {status}")
        with self._connect() as con:
            if status is not None:
                rows = con.execute(
                    "SELECT * FROM leave_requests WHERE employee_id = ? AND status = ? "
                    "ORDER BY start_date DESC, request_id DESC",
                    (employee_id, status),
                ).fetchall()
            else:
                rows = con.execute(
                    "SELECT * FROM leave_requests WHERE employee_id = ? "
                    "ORDER BY start_date DESC, request_id DESC",
                    (employee_id,),
                ).fetchall()
        return [dict(r) for r in rows]

    # ----------------------------------------------------------------------- TODO D
    def count_working_days(
        self,
        country: str,
        start: date,
        end: date,
        half_day: str | None = None,
    ) -> float:
        """Count working days in [start, end] inclusive, excluding weekends and country holidays."""
        if start > end:
            raise LeaveValidationError("start_date must be on or before end_date")
        with self._connect() as con:
            holidays = self._holidays(con, country)
        if half_day is not None:
            if half_day not in {"am", "pm"}:
                raise LeaveValidationError(f"half_day must be 'am' or 'pm', got {half_day!r}")
            if start != end:
                raise LeaveValidationError("Half-day leave must be a single day")
            if start.weekday() >= 5 or start in holidays:
                raise LeaveValidationError("Selected date is a weekend or public holiday")
            return 0.5
        count = 0
        d = start
        while d <= end:
            if d.weekday() < 5 and d not in holidays:
                count += 1
            d += timedelta(days=1)
        return float(count)

    # ----------------------------------------------------------------------- TODO E
    def _validate_leave_request(
        self,
        con: sqlite3.Connection,
        profile: dict[str, Any],
        leave_type: str,
        start_date: str,
        end_date: str,
        half_day: str | None,
    ) -> tuple[date, date, float, float]:
        """Validate all Acme Corp leave rules. Return (start, end, working_days, available)."""
        if leave_type in HRBP_TYPES:
            raise LeaveValidationError(
                f"{leave_type} leave is not self-service; please raise a request with your HRBP."
            )
        if leave_type not in SELF_SERVICE_TYPES:
            raise LeaveValidationError(f"Unsupported leave type: {leave_type}")
        try:
            start = date.fromisoformat(start_date)
            end = date.fromisoformat(end_date)
        except ValueError as exc:
            raise LeaveValidationError(f"Invalid ISO date: {exc}") from exc

        days = self.count_working_days(profile["country"], start, end, half_day)
        if days == 0:
            raise LeaveValidationError("Selected dates contain 0 working days (weekends/holidays)")

        if leave_type == "annual" and start < self.today:
            raise LeaveValidationError("Annual leave cannot be backdated into the past")
        if leave_type == "sick" and (self.today - start).days > SICK_BACKDATE_DAYS:
            raise LeaveValidationError(
                f"Sick leave can only be backdated up to {SICK_BACKDATE_DAYS} calendar days"
            )

        if days > MAX_CONSECUTIVE_DAYS:
            raise LeaveValidationError(
                f"Leave over {MAX_CONSECUTIVE_DAYS} consecutive working days requires "
                "Director (L6) approval via HRBP"
            )

        if leave_type == "annual" and days > 2:
            notice = (
                self.count_working_days(profile["country"], self.today, start - timedelta(days=1))
                if start > self.today
                else 0.0
            )
            if notice < ADVANCE_NOTICE_DAYS:
                raise LeaveValidationError(
                    f"Annual leave over 2 working days requires at least "
                    f"{ADVANCE_NOTICE_DAYS} working days' notice"
                )

        overlap = con.execute(
            "SELECT request_id FROM leave_requests "
            "WHERE employee_id = ? AND status IN ('pending', 'approved') "
            "AND start_date <= ? AND end_date >= ?",
            (profile["employee_id"], end_date, start_date),
        ).fetchone()
        if overlap is not None:
            raise LeaveValidationError(f"Dates overlap existing request {overlap['request_id']}")

        bal = self.get_leave_balance(profile["employee_id"], year=start.year)
        available = bal[leave_type]["available"]
        if days > available:
            raise LeaveValidationError(
                f"Insufficient {leave_type} leave balance: requested {days}, available {available}"
            )
        return start, end, days, available

    def preview_leave(
        self,
        employee_id: str,
        leave_type: str,
        start_date: str,
        end_date: str,
        *,
        half_day: str | None = None,
        reason: str | None = None,
    ) -> dict[str, Any]:
        """Step 1 of apply_leave: validate rules and return a preview + signed confirm_token."""
        profile = self.get_profile(employee_id)
        if profile is None:
            raise ValueError(f"Unknown employee_id: {employee_id}")
        with self._connect() as con:
            _, _, days, available = self._validate_leave_request(
                con, profile, leave_type, start_date, end_date, half_day
            )
        ph = _param_hash(leave_type, start_date, end_date, half_day, reason)
        token = self._sign_confirm_token(employee_id, ph)
        return {
            "status": "preview",
            "employee_id": employee_id,
            "leave_type": leave_type,
            "start_date": start_date,
            "end_date": end_date,
            "half_day": half_day,
            "working_days": days,
            "balance_before": available,
            "balance_after": available - days,
            "approver_id": profile["manager_id"],
            "confirm_token": token,
        }

    def confirm_leave(
        self,
        employee_id: str,
        leave_type: str,
        start_date: str,
        end_date: str,
        confirm_token: str,
        *,
        half_day: str | None = None,
        reason: str | None = None,
    ) -> dict[str, Any]:
        """Step 2 of apply_leave: verify confirm_token, enforce idempotency, insert pending row."""
        ph = _param_hash(leave_type, start_date, end_date, half_day, reason)
        jti = self._verify_confirm_token(confirm_token, employee_id, ph)
        with self._connect() as con:
            existing = con.execute(
                "SELECT * FROM leave_requests WHERE idempotency_key = ?", (jti,)
            ).fetchone()
            if existing is not None:
                year = date.fromisoformat(existing["start_date"]).year
                bal = self.get_leave_balance(employee_id, year=year)
                return {
                    "status": "submitted",
                    "request_id": existing["request_id"],
                    "employee_id": existing["employee_id"],
                    "leave_type": existing["leave_type"],
                    "start_date": existing["start_date"],
                    "end_date": existing["end_date"],
                    "half_day": existing["half_day"],
                    "working_days": existing["working_days"],
                    "balance_after": bal[existing["leave_type"]]["available"],
                    "approver_id": existing["approver_id"],
                    "idempotent_replay": True,
                }
            profile = self.get_profile(employee_id)
            if profile is None:
                raise ValueError(f"Unknown employee_id: {employee_id}")
            start, _, days, available = self._validate_leave_request(
                con, profile, leave_type, start_date, end_date, half_day
            )
            request_id = f"LR-{start.year}-{jti[:8].upper()}"
            created_at = datetime(
                self.today.year, self.today.month, self.today.day, 12, 0
            ).isoformat()
            con.execute(
                "INSERT INTO leave_requests VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    request_id,
                    employee_id,
                    leave_type,
                    start_date,
                    end_date,
                    half_day,
                    days,
                    "pending",
                    reason,
                    profile["manager_id"],
                    created_at,
                    None,
                    jti,
                ),
            )
            con.commit()
        return {
            "status": "submitted",
            "request_id": request_id,
            "employee_id": employee_id,
            "leave_type": leave_type,
            "start_date": start_date,
            "end_date": end_date,
            "half_day": half_day,
            "working_days": days,
            "balance_after": available - days,
            "approver_id": profile["manager_id"],
            "idempotent_replay": False,
        }
