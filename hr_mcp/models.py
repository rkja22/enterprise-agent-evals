"""Shared data types for the HR MCP server."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Caller:
    """Who is asking. Built by auth.py from the session/token, never from the model."""

    employee_id: str
    country: str  # "IN" | "US" | "SG"
    grade: str  # "L1".."L6"


@dataclass(frozen=True)
class Chunk:
    """One `##` section of a policy doc, with a copy of the doc's frontmatter."""

    chunk_id: str  # "<doc_id>#<slug(heading)>", e.g. "parental-leave-in#paternity-leave"
    doc_id: str
    title: str
    heading: str
    text: str  # section text only (what the model sees)
    countries: tuple[str, ...]  # ("IN",) or ("global",)
    min_grade: str
    max_grade: str
    policy_type: str
    confidential: bool
    effective_date: str  # ISO "2027-01-01"
    superseded_by: str | None
    source: str  # "hr_official" | "community_wiki"

    @property
    def index_text(self) -> str:
        """What BM25 and the embedding model see: contextual header + section text."""
        return f"{self.title} > {self.heading}\n\n{self.text}"


@dataclass
class SearchResult:
    chunk: Chunk
    score: float  # RRF score
    bm25_rank: int | None = None  # 1-based rank in the BM25 list (None = not in top N)
    dense_rank: int | None = None  # 1-based rank in the dense list
