"""Caller identity resolution (stdio env var OR HTTP bearer JWT).

Security invariant: MCP tools NEVER accept `employee_id` from the LLM. Instead, the server
resolves a `SessionContext` via this module — from `HR_EMPLOYEE_ID` in stdio mode, or from a
signed HS256 bearer token in Streamable HTTP mode — and looks up country/grade live in the HRIS.

Run tests with:
    uv run pytest tests/test_auth.py
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

import jwt

from hr_mcp.config import JWT_SECRET
from hr_mcp.hris import HRIS
from hr_mcp.models import Caller


class AuthError(Exception):
    """Raised when the caller cannot be authenticated or is inactive/unknown."""


@dataclass(frozen=True)
class SessionContext:
    """Authenticated caller plus the eval/HTTP session_id (used to pick a DB copy)."""

    caller: Caller
    session_id: str | None = None


def mint_token(
    employee_id: str,
    session_id: str | None = None,
    *,
    secret: str = JWT_SECRET,
    ttl_seconds: int = 3600,
) -> str:
    """Create a signed HS256 fake-SSO token (used by evals and HTTP clients)."""
    payload: dict = {"sub": employee_id, "exp": int(time.time()) + ttl_seconds}
    if session_id is not None:
        payload["sid"] = session_id
    return jwt.encode(payload, secret, algorithm="HS256")


# --------------------------------------------------------------------------- TODO 1
def caller_from_token(
    token: str,
    hris: HRIS,
    *,
    secret: str = JWT_SECRET,
) -> SessionContext:
    """Verify a bearer JWT and build a SessionContext from live HRIS data."""
    raw = token.strip()
    if raw.lower().startswith("bearer "):
        raw = raw[7:].strip()
    if not raw:
        raise AuthError("Missing bearer token")
    try:
        claims = jwt.decode(raw, secret, algorithms=["HS256"])
    except jwt.PyJWTError as exc:
        raise AuthError(f"Invalid or expired token: {exc}") from exc
    employee_id = claims.get("sub")
    if not employee_id:
        raise AuthError("Token missing sub claim")
    profile = hris.get_profile(employee_id)
    if profile is None or profile["employment_status"] != "active":
        raise AuthError(f"Unknown or inactive employee: {employee_id}")
    return SessionContext(
        caller=Caller(employee_id, profile["country"], profile["grade"]),
        session_id=claims.get("sid"),
    )


# --------------------------------------------------------------------------- TODO 2
def caller_from_env(
    hris: HRIS,
    *,
    env_var: str = "HR_EMPLOYEE_ID",
) -> SessionContext:
    """Resolve the caller from an environment variable (stdio mode: Claude Desktop / Inspector)."""
    employee_id = os.getenv(env_var, "").strip()
    if not employee_id:
        raise AuthError(f"{env_var} is not set")
    profile = hris.get_profile(employee_id)
    if profile is None or profile["employment_status"] != "active":
        raise AuthError(f"Unknown or inactive employee: {employee_id}")
    return SessionContext(
        caller=Caller(employee_id, profile["country"], profile["grade"]),
        session_id="stdio",
    )
