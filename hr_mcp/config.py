"""Paths and settings shared by the server and the eval harness."""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
POLICIES_DIR = DATA_DIR / "policies"
SEED_DB_PATH = DATA_DIR / "hris.sqlite"
INDEX_DIR = DATA_DIR / "index"          # generated: chunks.jsonl, embeddings.npy
SESSIONS_DIR = REPO_ROOT / ".sessions"  # generated: per-session DB copies
AUDIT_LOG_PATH = REPO_ROOT / ".sessions" / "audit.jsonl"

EMBEDDING_MODEL = os.getenv("HR_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
JWT_SECRET = os.getenv("HR_JWT_SECRET", "dev-only-secret-change-me")
GRADES = ("L1", "L2", "L3", "L4", "L5", "L6")
