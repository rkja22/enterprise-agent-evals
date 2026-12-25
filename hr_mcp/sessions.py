"""Per-session SQLite copies so eval cases (and concurrent users) never step on each other.

In HTTP/eval mode, each case sends a bearer token with its own `session_id`. The first time
the server sees a new `session_id`, SessionManager copies `data/hris.sqlite` into
`.sessions/<id>.sqlite`. Writes (`apply_leave`) stay isolated in that throwaway copy.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

from hr_mcp.config import SEED_DB_PATH, SESSIONS_DIR

_SAFE_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class SessionManager:
    """Maps a session_id to its own isolated copy of the seed HRIS SQLite database."""

    def __init__(self, seed_db: Path = SEED_DB_PATH, sessions_dir: Path = SESSIONS_DIR):
        self.seed_db = seed_db
        self.sessions_dir = sessions_dir

    def db_path(self, session_id: str | None) -> Path:
        """Return the SQLite path for `session_id`, copying from `seed_db` on first use."""
        sid = session_id or "default"
        if not _SAFE_ID.match(sid):
            raise ValueError(f"Invalid session_id: {sid!r}")
        if not self.seed_db.exists():
            raise FileNotFoundError(
                f"Seed HRIS DB not found at {self.seed_db}. Run: uv run python data/seed_hris.py"
            )

        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        target = self.sessions_dir / f"{sid}.sqlite"
        if not target.exists():
            # Copy via temp file then atomic rename so concurrent requests never read a half-copy.
            tmp = self.sessions_dir / f".{sid}.tmp"
            shutil.copy2(self.seed_db, tmp)
            tmp.replace(target)
        return target

    def cleanup(self, session_id: str) -> None:
        """Delete one session's DB copy (if it exists)."""
        if not _SAFE_ID.match(session_id):
            raise ValueError(f"Invalid session_id: {session_id!r}")
        target = self.sessions_dir / f"{session_id}.sqlite"
        if target.exists():
            target.unlink()

    def cleanup_all(self) -> int:
        """Delete all session DB copies in `sessions_dir`. Returns count removed."""
        if not self.sessions_dir.exists():
            return 0
        removed = 0
        for p in self.sessions_dir.glob("*.sqlite"):
            p.unlink()
            removed += 1
        return removed
