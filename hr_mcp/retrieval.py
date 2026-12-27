"""Online retrieval: permission filter -> BM25 + dense -> RRF -> top k.

Step 2 (done): is_visible()                    uv run pytest tests/test_visibility.py
Step 3 (done): BM25-only search                uv run pytest tests/test_bm25.py
Step 4 (done): dense cosine search             uv run pytest tests/test_dense.py
Step 5 (now):  RRF fusion (TODOs F & G)        uv run pytest tests/test_hybrid.py
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from hr_mcp.config import EMBEDDING_MODEL, GRADES, INDEX_DIR
from hr_mcp.index import load_index
from hr_mcp.models import Caller, Chunk, SearchResult

# bge-small was trained asymmetrically: add this prefix to QUERIES only, never to chunks.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def is_visible(
    chunk: Chunk,
    caller: Caller,
    *,
    country: str | None = None,
    include_history: bool = False,
) -> bool:
    """Return True only if `caller` is allowed to see `chunk`. All three rules must pass.

    Rule 1: Country
        target = country if country is given, otherwise caller.country
        visible if "global" is in chunk.countries, or target is in chunk.countries.
        (The `country` override lets an India employee ask "what's the US policy?".)

    Rule 2: Grade (ALWAYS the caller's own grade; the override never changes this)
        visible if chunk.min_grade <= caller.grade <= chunk.max_grade
        Compare positions, not strings: GRADES.index("L2") == 1, GRADES.index("L6") == 5.

    Rule 3: History
        if chunk.superseded_by is not None (an old version), it's visible only when
        include_history is True.

    Examples:
        Priya (IN, L2) + "parental-leave-in" (IN, L1-L6)            -> True
        Priya (IN, L2) + "parental-leave-us" (US, L1-L6)            -> False (country)
        Priya, country="US" + "parental-leave-us"                   -> True  (override)
        Priya, country="US" + "executive-compensation" (L6-L6)      -> False (grade wins)
        Arjun (IN, L5) + "on-call-allowance" (global, L1-L4)        -> False (above max)
        Priya + "annual-leave-in-2024" (superseded)                 -> False
        Priya + "annual-leave-in-2024", include_history=True        -> True

    Hint: write each rule as a small boolean, e.g. `country_ok = ...`, `grade_ok = ...`,
    `history_ok = ...`, then `return country_ok and grade_ok and history_ok`.
    That's about 6 lines, and much easier to debug than one long expression.
    """
    target = country or caller.country
    country_ok = target in chunk.countries or "global" in chunk.countries
    g = GRADES.index
    grade_ok = g(chunk.min_grade) <= g(caller.grade) <= g(chunk.max_grade)
    history_ok = chunk.superseded_by is None or include_history
    return country_ok and grade_ok and history_ok


# =========================================================================== Step 3: BM25


# --------------------------------------------------------------------------- TODO A
def tokenize(text: str) -> list[str]:
    """Lowercase, then keep runs of letters/digits.

    "How many Paternity-leave days in 2027?" -> ["how", "many", "paternity", "leave", "days",
                                                  "in", "2027"]
    Hint: one line, re.findall(r"[a-z0-9]+", ...). Use the SAME function for chunks and queries,
    or they won't match.
    """
    text = text.lower()
    return re.findall(r"[a-z0-9]+", text)


# =========================================================================== Step 5: RRF Fusion


# --------------------------------------------------------------------------- TODO F
def rrf_fuse(
    bm25_rows: list[int],
    dense_rows: list[int],
    *,
    rrf_k: int = 60,
) -> list[tuple[int, float]]:
    """Merge two ranked lists of row indexes using Reciprocal Rank Fusion.

    Formula: for each row `r`,
        score(r) = sum over lists containing r of  1.0 / (rrf_k + 1_based_rank)

    Example (rrf_k=60):
        bm25_rows  = [4, 2, 7]    -> row 4 gets 1/61, row 2 gets 1/62, row 7 gets 1/63
        dense_rows = [2, 9, 4]    -> row 2 gets +1/61, row 9 gets 1/62, row 4 gets +1/63
        totals: row 2 (1/62 + 1/61) == row 4 (1/61 + 1/63? wait: 1/62+1/61 > 1/61+1/63!)
        So row 2 wins because it was high in BOTH lists.

    Hints:
      - Start with `scores: dict[int, float] = {}`.
      - Loop over `bm25_rows` with `enumerate(..., start=1)`, adding `1.0 / (rrf_k + rank)`.
      - Do the same for `dense_rows`.
      - Return `sorted(scores.items(), key=lambda x: (-x[1], x[0]))` (score desc, tie-break by row).
    """
    scores = {}
    for rank, row in enumerate(bm25_rows, start=1):
        scores[row] = scores.get(row, 0) + 1.0 / (rrf_k + rank)
    for rank, row in enumerate(dense_rows, start=1):
        scores[row] = scores.get(row, 0) + 1.0 / (rrf_k + rank)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))


class PolicyRetriever:
    """Searches chunks on behalf of a caller. Build once at server start, then call search().

    Rows: self.chunks[i] is chunk i. Every ranking below is a list of ROW INDEXES (ints),
    best first, so BM25 and (later) dense rankings can be merged by index.
    """

    def __init__(
        self,
        chunks: list[Chunk],
        embeddings: np.ndarray | None = None,
        encode_query: Callable[[str], np.ndarray] | None = None,
    ):
        self.chunks = chunks
        self.embeddings = embeddings
        self.encode_query = encode_query
        # BM25 needs each chunk as a list of tokens. Index the contextual header too.
        self.bm25 = BM25Okapi([tokenize(c.index_text) for c in chunks])

    @classmethod
    def from_index(
        cls,
        index_dir: Path = INDEX_DIR,
        *,
        model_name: str = EMBEDDING_MODEL,
    ) -> PolicyRetriever:
        """Load the saved index and the embedding model ONCE at server startup."""
        from sentence_transformers import SentenceTransformer

        chunks, embeddings = load_index(index_dir)
        model = SentenceTransformer(model_name, device="cpu")
        return cls(
            chunks,
            embeddings=embeddings,
            encode_query=lambda text: model.encode(
                text, normalize_embeddings=True, show_progress_bar=False
            ),
        )

    # ----------------------------------------------------------------------- TODO B
    def visible_rows(
        self, caller: Caller, *, country: str | None = None, include_history: bool = False
    ) -> list[int]:
        """Row indexes of the chunks this caller may see, in row order.

        Hint: a list comprehension over enumerate(self.chunks) using is_visible().
        """
        return [
            i
            for i, c in enumerate(self.chunks)
            if is_visible(c, caller, country=country, include_history=include_history)
        ]

    # ----------------------------------------------------------------------- TODO C
    def bm25_ranking(self, query: str, rows: list[int], n: int = 20) -> list[tuple[int, float]]:
        """Rank ONLY `rows` by BM25. Return up to n (row, score) pairs, best first.

        - scores = self.bm25.get_scores(tokenize(query))   -> one score per chunk (all rows)
        - Keep only rows in `rows` (the visible ones) AND with score > 0
          (score 0 means no query word appears in the chunk: not a match).
        - Sort by score descending. For ties, the lower row index comes first, so results are
          deterministic: sort key (-score, row).
        - Return the first n.
        """
        scores = self.bm25.get_scores(tokenize(query))
        ranked = []
        for row in rows:
            score = float(scores[row])
            if score > 0:
                ranked.append((row, score))
        ranked.sort(key=lambda x: (-x[1], x[0]))
        return ranked[:n]

    # ----------------------------------------------------------------------- TODO E
    def dense_ranking(self, query: str, rows: list[int], n: int = 20) -> list[tuple[int, float]]:
        """Rank ONLY `rows` by cosine similarity. Return up to n (row, score) pairs, best first.

        Steps:
          1. If self.embeddings is None or self.encode_query is None, raise RuntimeError.
          2. If not query.strip() or not rows, return [].
          3. Embed the query WITH BGE_QUERY_PREFIX:
                 q = np.asarray(self.encode_query(BGE_QUERY_PREFIX + query), dtype=np.float32)
          4. Score ONLY the visible rows (remember: vectors are already length 1, so cosine = @):
                 visible = np.array(rows, dtype=int)
                 scores = self.embeddings[visible] @ q
          5. Sort descending:
                 order = np.argsort(-scores, kind="stable")[:n]
          6. Map positions back to ORIGINAL chunk row indexes via `visible[i]`:
                 return [(int(visible[i]), float(scores[i])) for i in order]
        """
        if self.encode_query is None or self.embeddings is None:
            raise RuntimeError("Embeddings not loaded: call from_index() first")
        if not query.strip() or not rows:
            return []
        
        q = np.asarray(self.encode_query(BGE_QUERY_PREFIX + query), dtype=np.float32)
        visible = np.array(rows, dtype=int)
        scores = self.embeddings[visible] @ q
        order = np.argsort(-scores, kind="stable")[:n]
        return [(int(visible[i]), float(scores[i])) for i in order]

    # ----------------------------------------------------------------------- TODO G
    def search(
        self,
        query: str,
        caller: Caller,
        *,
        country: str | None = None,
        include_history: bool = False,
        k: int = 5,
        mode: str = "hybrid",
    ) -> list[SearchResult]:
        """Hybrid permission-aware search: filter -> BM25 + dense -> RRF -> top k.

        Upgrade this method from BM25-only to hybrid RRF:
          1. Validate `mode` is in {"hybrid", "bm25", "dense"} (raise ValueError otherwise).
          2. `rows = self.visible_rows(caller, country=country, include_history=include_history)`
          3. `pool = max(20, k)`   (take at least top 20 from each retriever before fusing)
          4. `bm25_rows`: if mode in ("hybrid", "bm25"),
                 `[r for r, _ in self.bm25_ranking(query, rows, n=pool)]` else `[]`
          5. `dense_rows`: if mode == "dense" or (mode == "hybrid" and self.embeddings is not None
                 and self.encode_query is not None):
                 `[r for r, _ in self.dense_ranking(query, rows, n=pool)]` else `[]`
             (This keeps BM25-only tests working when no embeddings are loaded!)
          6. `fused = rrf_fuse(bm25_rows, dense_rows)`
          7. Build lookup dicts for 1-based ranks:
                 `bm25_rank = {row: i for i, row in enumerate(bm25_rows, start=1)}`
                 `dense_rank = {row: i for i, row in enumerate(dense_rows, start=1)}`
          8. Return top `k` as:
                 SearchResult(
                     chunk=self.chunks[row],
                     score=score,
                     bm25_rank=bm25_rank.get(row),
                     dense_rank=dense_rank.get(row),
                 )
        """
        if mode not in {"hybrid", "bm25", "dense"}:
            raise ValueError(f"Invalid mode: {mode}")

        rows = self.visible_rows(caller, country=country, include_history=include_history)
        pool = max(20, k)

        bm25_rows = (
            [r for r, _ in self.bm25_ranking(query, rows, n=pool)]
            if mode in ("hybrid", "bm25")
            else []
        )
        has_dense = self.embeddings is not None and self.encode_query is not None
        dense_rows = (
            [r for r, _ in self.dense_ranking(query, rows, n=pool)]
            if mode == "dense" or (mode == "hybrid" and has_dense)
            else []
        )

        fused = rrf_fuse(bm25_rows, dense_rows)
        bm25_rank = {row: i for i, row in enumerate(bm25_rows, start=1)}
        dense_rank = {row: i for i, row in enumerate(dense_rows, start=1)}

        return [
            SearchResult(
                chunk=self.chunks[row],
                score=score,
                bm25_rank=bm25_rank.get(row),
                dense_rank=dense_rank.get(row),
            )
            for row, score in fused[:k]
        ]
