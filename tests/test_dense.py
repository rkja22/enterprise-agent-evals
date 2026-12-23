"""Tests for Step 4: offline embedding index (TODOs 6-7) + dense cosine search (TODO E).

These use a tiny fake encoder so they run offline in <0.2s without downloading bge-small.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from hr_mcp.config import POLICIES_DIR
from hr_mcp.index import build_index, load_corpus, load_index
from hr_mcp.models import Chunk
from hr_mcp.retrieval import BGE_QUERY_PREFIX, PolicyRetriever


def make_chunk(cid: str, text: str = "body") -> Chunk:
    return Chunk(
        chunk_id=cid,
        doc_id=cid.split("#")[0],
        title="Title",
        heading="Heading",
        text=text,
        countries=("IN",),
        min_grade="L1",
        max_grade="L6",
        policy_type="leave",
        confidential=False,
        effective_date="2027-01-01",
        superseded_by=None,
        source="hr_official",
    )


def fake_batch_encode(texts: list[str]) -> np.ndarray:
    """Deterministic unit-length 4D vectors from text length/chars (no ML model needed)."""
    vecs = np.zeros((len(texts), 4), dtype=np.float32)
    for i, t in enumerate(texts):
        vecs[i] = [len(t) % 7 + 1, t.count("e") % 5 + 1, t.count("a") % 5 + 1, (i % 4) + 1]
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


# ---------------------------------------------------------------- TODO 6 & 7: build/load index
def test_build_index_writes_files_without_query_prefix(tmp_path: Path):
    seen_texts: list[str] = []

    def spy_encode(texts: list[str]) -> np.ndarray:
        seen_texts.extend(texts)
        return fake_batch_encode(texts)

    out_dir = tmp_path / "index"
    manifest = build_index(POLICIES_DIR, out_dir, model_name="fake-model", encode=spy_encode)

    assert (out_dir / "chunks.jsonl").exists()
    assert (out_dir / "embeddings.npy").exists()
    assert (out_dir / "manifest.json").exists()

    # Chunks must be embedded with contextual header, NEVER with the bge query prefix.
    assert len(seen_texts) == manifest["n_chunks"]
    assert all(" > " in t for t in seen_texts)
    assert not any(t.startswith(BGE_QUERY_PREFIX) for t in seen_texts)

    saved_manifest = json.loads((out_dir / "manifest.json").read_text())
    assert saved_manifest == manifest
    assert manifest["model"] == "fake-model"
    assert manifest["dim"] == 4
    assert len(manifest["corpus_hash"]) == 16


def test_load_index_round_trip(tmp_path: Path):
    out_dir = tmp_path / "index"
    build_index(POLICIES_DIR, out_dir, model_name="fake-model", encode=fake_batch_encode)

    chunks, embeddings = load_index(out_dir)
    expected = load_corpus(POLICIES_DIR)

    assert chunks == expected
    assert isinstance(chunks[0].countries, tuple), "countries must be a tuple, not a list"
    hash(chunks[0])  # frozen + tuple -> hashable
    assert embeddings.dtype == np.float32
    assert embeddings.shape == (len(expected), 4)


def test_load_index_raises_on_length_mismatch(tmp_path: Path):
    out_dir = tmp_path / "index"
    build_index(POLICIES_DIR, out_dir, model_name="fake-model", encode=fake_batch_encode)
    # Corrupt embeddings.npy to have fewer rows than chunks.jsonl
    np.save(out_dir / "embeddings.npy", np.zeros((3, 4), dtype=np.float32))
    with pytest.raises(ValueError):
        load_index(out_dir)


# ---------------------------------------------------------------- TODO E: dense_ranking
def test_dense_ranking_scores_and_maps_non_contiguous_rows():
    # 5 chunks, 3D normalized vectors (like the toy math walkthrough)
    chunks = [make_chunk(f"doc-{i}#sec") for i in range(5)]
    raw = np.array(
        [
            [1.0, 0.0, 0.0],  # row 0 (NOT visible) -> would be #1 if filter were skipped!
            [0.0, 1.0, 0.0],  # row 1 (visible) -> cosine 0.0
            [0.6, 0.8, 0.0],  # row 2 (visible) -> cosine 0.6
            [0.0, 0.0, 1.0],  # row 3 (NOT visible)
            [0.8, 0.6, 0.0],  # row 4 (visible) -> cosine 0.8 (best visible!)
        ],
        dtype=np.float32,
    )
    seen_queries: list[str] = []

    def fake_q(text: str) -> np.ndarray:
        seen_queries.append(text)
        return np.array([1.0, 0.0, 0.0], dtype=np.float32)

    retriever = PolicyRetriever(chunks, embeddings=raw, encode_query=fake_q)
    # Pass non-contiguous visible rows [1, 2, 4] to catch missing visible[i] mapping bugs!
    ranked = retriever.dense_ranking("dad leave", rows=[1, 2, 4], n=2)

    # Must prepend the bge query prefix
    assert seen_queries == [BGE_QUERY_PREFIX + "dad leave"]
    # Must return original row indexes (4, then 2) and plain Python ints/floats
    assert [r for r, _ in ranked] == [4, 2]
    assert ranked[0][1] == pytest.approx(0.8, abs=1e-5)
    assert ranked[1][1] == pytest.approx(0.6, abs=1e-5)
    assert all(type(r) is int and type(s) is float for r, s in ranked)


def test_dense_ranking_edge_cases():
    chunks = [make_chunk("doc-0#sec")]
    emb = np.array([[1.0, 0.0]], dtype=np.float32)
    r = PolicyRetriever(chunks, embeddings=emb, encode_query=lambda _: np.array([1.0, 0.0]))
    assert r.dense_ranking("", rows=[0]) == []
    assert r.dense_ranking("   ", rows=[0]) == []
    assert r.dense_ranking("leave", rows=[]) == []

    bm25_only = PolicyRetriever(chunks)
    with pytest.raises(RuntimeError):
        bm25_only.dense_ranking("leave", rows=[0])
