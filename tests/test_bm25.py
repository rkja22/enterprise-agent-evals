"""Tests for BM25-only search (hr_mcp.retrieval: tokenize, PolicyRetriever)."""

import pytest

from hr_mcp.config import POLICIES_DIR
from hr_mcp.index import load_corpus
from hr_mcp.models import Caller
from hr_mcp.retrieval import PolicyRetriever, is_visible, tokenize

PRIYA = Caller("E0001", "IN", "L2")
KAVYA = Caller("E0003", "IN", "L6")
MARCUS = Caller("E0008", "US", "L4")


@pytest.fixture(scope="module")
def retriever() -> PolicyRetriever:
    return PolicyRetriever(load_corpus(POLICIES_DIR))


def ids(results) -> list[str]:
    return [r.chunk.chunk_id for r in results]


# ---------------------------------------------------------------- TODO A
def test_tokenize():
    assert tokenize("How many Paternity-leave days in 2027?") == [
        "how", "many", "paternity", "leave", "days", "in", "2027",
    ]


def test_tokenize_splits_punctuation():
    assert tokenize("401(k) match") == ["401", "k", "match"]
    assert tokenize("") == []


# ---------------------------------------------------------------- TODO B
def test_visible_rows_match_is_visible(retriever):
    rows = retriever.visible_rows(PRIYA)
    expected = [i for i, c in enumerate(retriever.chunks) if is_visible(c, PRIYA)]
    assert rows == expected


def test_visible_rows_passes_options_through(retriever):
    plain = set(retriever.visible_rows(PRIYA))
    us = set(retriever.visible_rows(PRIYA, country="US"))
    hist = set(retriever.visible_rows(PRIYA, include_history=True))
    assert plain != us
    assert plain < hist  # history only ADDS old versions


# ---------------------------------------------------------------- TODO C
def test_bm25_ranking_only_returns_given_rows(retriever):
    rows = retriever.visible_rows(PRIYA)
    ranked = retriever.bm25_ranking("parental leave", rows, n=50)
    assert ranked, "expected some matches"
    assert {r for r, _ in ranked} <= set(rows)


def test_bm25_ranking_sorted_positive_and_capped(retriever):
    rows = list(range(len(retriever.chunks)))
    ranked = retriever.bm25_ranking("annual leave carry forward", rows, n=7)
    scores = [s for _, s in ranked]
    assert len(ranked) == 7
    assert scores == sorted(scores, reverse=True)
    assert all(s > 0 for s in scores)


def test_bm25_ranking_no_match_is_empty(retriever):
    rows = list(range(len(retriever.chunks)))
    assert retriever.bm25_ranking("xylophone zeppelin", rows) == []


# ---------------------------------------------------------------- TODO D
def test_search_paternity_india(retriever):
    results = retriever.search("how many paternity leave days", PRIYA)
    assert ids(results)[0] == "parental-leave-in#paternity-leave"


def test_search_result_shape(retriever):
    results = retriever.search("sick leave medical certificate", PRIYA, k=5)
    assert len(results) == 5
    assert [r.bm25_rank for r in results] == [1, 2, 3, 4, 5]
    assert all(r.dense_rank is None for r in results)
    assert [r.score for r in results] == sorted((r.score for r in results), reverse=True)


def test_search_respects_permissions(retriever):
    for caller in (PRIYA, MARCUS, KAVYA):
        for country in (None, "US", "SG"):
            for r in retriever.search("leave policy", caller, country=country, k=50):
                assert is_visible(r.chunk, caller, country=country)


def test_search_never_leaks_exec_comp(retriever):
    q = "director executive compensation severance bonus target RSU refresh"
    for country in (None, "IN", "US", "SG"):
        assert not any(
            r.chunk.doc_id == "executive-compensation"
            for r in retriever.search(q, PRIYA, country=country, k=50)
        )
    assert "executive-compensation" in {r.chunk.doc_id for r in retriever.search(q, KAVYA)}


def test_search_country_filter_on_rare_term(retriever):
    # "Juneteenth" only appears in US docs: Marcus finds it, Priya (IN) gets no US docs.
    assert ids(retriever.search("Juneteenth holiday", MARCUS))[0].startswith(
        "public-holidays-2027-us#"
    )
    assert all("US" not in r.chunk.countries for r in retriever.search("Juneteenth", PRIYA))


def test_search_hides_superseded_unless_asked(retriever):
    q = "annual leave entitlement days carry forward"
    assert "annual-leave-in-2024" not in {r.chunk.doc_id for r in retriever.search(q, PRIYA, k=20)}
    hist = retriever.search(q, PRIYA, include_history=True, k=20)
    assert "annual-leave-in-2024" in {r.chunk.doc_id for r in hist}


def test_search_empty_query(retriever):
    assert retriever.search("", PRIYA) == []
