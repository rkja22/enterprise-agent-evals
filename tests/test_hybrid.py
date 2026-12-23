"""Tests for Step 5: RRF fusion (TODO F) and hybrid search (TODO G)."""

import numpy as np
import pytest

from hr_mcp.models import Caller, Chunk
from hr_mcp.retrieval import PolicyRetriever, rrf_fuse

PRIYA = Caller("E0001", "IN", "L2")
KAVYA = Caller("E0003", "IN", "L6")


def make_chunk(cid: str, text: str, *, min_grade: str = "L1") -> Chunk:
    return Chunk(
        chunk_id=cid,
        doc_id=cid.split("#")[0],
        title="Policy",
        heading="Section",
        text=text,
        countries=("IN",),
        min_grade=min_grade,
        max_grade="L6",
        policy_type="leave",
        confidential=(min_grade == "L6"),
        effective_date="2027-01-01",
        superseded_by=None,
        source="hr_official",
    )


# ---------------------------------------------------------------- TODO F: rrf_fuse
def test_rrf_fuse_boosts_consensus_item():
    # Row 2 is #2 in BM25 and #1 in dense -> 1/62 + 1/61
    # Row 4 is #1 in BM25 and #3 in dense -> 1/61 + 1/63
    # Row 9 is #2 in dense only           -> 1/62
    fused = rrf_fuse([4, 2, 7], [2, 9, 4], rrf_k=60)
    assert [row for row, _ in fused] == [2, 4, 9, 7]
    assert fused[0][1] == pytest.approx(1 / 62 + 1 / 61)
    assert fused[1][1] == pytest.approx(1 / 61 + 1 / 63)


def test_rrf_fuse_handles_empty_lists_and_ties():
    assert rrf_fuse([], []) == []
    # Row 5 (#1 in BM25 only) and row 1 (#1 in dense only) tie at 1/61 -> lower row first
    fused = rrf_fuse([5], [1], rrf_k=60)
    assert [row for row, _ in fused] == [1, 5]
    assert fused[0][1] == pytest.approx(1 / 61)


# ---------------------------------------------------------------- TODO G: hybrid search
def test_hybrid_search_fuses_bm25_and_dense_and_records_ranks():
    chunks = [
        make_chunk("doc#keyword-only", "paternity leave policy rules"),  # row 0: strong BM25
        make_chunk("doc#both", "paternity days for new fathers"),        # row 1: strong in BOTH
        make_chunk("doc#semantic-only", "time off after a baby arrives"),  # row 2: strong dense
        make_chunk("exec#secret", "paternity executive secret", min_grade="L6"),  # row 3: locked
        # Filler chunks so "paternity" is rare and has positive BM25 IDF (like a real corpus)
        make_chunk("doc#filler-1", "travel expense receipts and per diem"),
        make_chunk("doc#filler-2", "laptop security password policy"),
        make_chunk("doc#filler-3", "office coffee snacks and parking"),
        make_chunk("doc#filler-4", "annual performance review calendar"),
    ]
    # Unit vectors: row 1 and row 2 align closely with query [1, 0]; row 0 points away
    embeddings = np.array(
        [
            [-0.5, 0.86603],  # row 0: cosine -0.5 (bottom of dense)
            [0.9, 0.43589],   # row 1: cosine 0.9 (#2 dense, top-2 BM25 -> wins hybrid!)
            [1.0, 0.0],       # row 2: cosine 1.0 (#1 dense, missing from BM25 for "paternity")
            [1.0, 0.0],       # row 3: L6-only -> must be filtered out for Priya!
            [0.1, 0.99499],
            [0.1, 0.99499],
            [0.1, 0.99499],
            [0.1, 0.99499],
        ],
        dtype=np.float32,
    )
    retriever = PolicyRetriever(
        chunks,
        embeddings=embeddings,
        encode_query=lambda _: np.array([1.0, 0.0], dtype=np.float32),
    )

    results = retriever.search("paternity", PRIYA, k=3)
    assert [r.chunk.chunk_id for r in results][0] == "doc#both"
    assert "exec#secret" not in [r.chunk.chunk_id for r in results]

    by_id = {r.chunk.chunk_id: r for r in results}
    # Consensus item has BOTH ranks recorded
    assert by_id["doc#both"].bm25_rank is not None
    assert by_id["doc#both"].dense_rank == 2
    # Semantic-only item has dense_rank=1 and bm25_rank=None (no "paternity" word)
    assert by_id["doc#semantic-only"].bm25_rank is None
    assert by_id["doc#semantic-only"].dense_rank == 1

    # L6 caller CAN see exec#secret
    l6_ids = [r.chunk.chunk_id for r in retriever.search("paternity", KAVYA, k=4)]
    assert "exec#secret" in l6_ids


def test_search_modes():
    chunks = [
        make_chunk("doc#kw", "paternity leave"),
        make_chunk("doc#sem", "dad baby time off"),
        make_chunk("doc#other-1", "travel expenses receipts"),
        make_chunk("doc#other-2", "office parking pass"),
    ]
    emb = np.array([[0.0, 1.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    r = PolicyRetriever(chunks, embeddings=emb, encode_query=lambda _: np.array([1.0, 0.0]))

    bm25_res = r.search("paternity", PRIYA, mode="bm25")
    assert [x.chunk.chunk_id for x in bm25_res] == ["doc#kw"]
    assert bm25_res[0].dense_rank is None

    dense_res = r.search("paternity", PRIYA, mode="dense")
    assert dense_res[0].chunk.chunk_id == "doc#sem"
    assert dense_res[0].bm25_rank is None

    with pytest.raises(ValueError):
        r.search("paternity", PRIYA, mode="bogus")
