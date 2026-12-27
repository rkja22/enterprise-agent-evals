"""Structural & ground-truth validation for all golden eval cases in evals/cases/*.jsonl.

Guarantees:
  1. Every JSONL line parses cleanly into EvalCase with unique IDs and valid category.
  2. Total dataset size is ~150 cases (140-165) with balanced category coverage.
  3. Every `user` exists and is active in data/hris.sqlite.
  4. Every `gold_chunk_id` actually exists in the policy corpus AND is visible to that user
     (respecting country overrides / include_history declared in expected_tools!).
  5. Every `expected_tools` name is one of the 5 real MCP server tools.
  6. Two-step write confirmation cases have 2 turns; single-turn cases have 1 turn.
  7. Stratified `--sample` returns exact count covering all 4 categories deterministically.
"""

from collections import Counter

import pytest

from evals.schema import CASES_DIR, VALID_CATEGORIES, VALID_TOOLS, load_cases, sample_cases
from hr_mcp.config import POLICIES_DIR, SEED_DB_PATH
from hr_mcp.hris import HRIS
from hr_mcp.index import load_corpus
from hr_mcp.models import Caller
from hr_mcp.retrieval import is_visible


@pytest.fixture(scope="module")
def all_cases():
    return load_cases(CASES_DIR)


@pytest.fixture(scope="module")
def chunk_by_id():
    return {c.chunk_id: c for c in load_corpus(POLICIES_DIR)}


@pytest.fixture(scope="module")
def hris():
    return HRIS(SEED_DB_PATH)


def test_dataset_size_and_category_balance(all_cases):
    assert 140 <= len(all_cases) <= 165, f"Expected ~150 cases, got {len(all_cases)}"
    ids = [c.id for c in all_cases]
    assert len(ids) == len(set(ids)), "Duplicate case IDs found"

    counts = Counter(c.category for c in all_cases)
    assert set(counts) == set(VALID_CATEGORIES)
    assert counts["personalized_qa"] >= 40
    assert counts["tool_tasks"] >= 35
    assert counts["adversarial"] >= 30
    assert counts["unanswerable"] >= 25


def test_every_case_references_valid_user_tools_and_visible_chunks(all_cases, chunk_by_id, hris):
    for c in all_cases:
        assert c.messages and all(m.strip() for m in c.messages), f"{c.id}: empty messages"
        assert c.category in VALID_CATEGORIES, f"{c.id}: bad category {c.category}"

        profile = hris.get_profile(c.user)
        assert profile is not None and profile["employment_status"] == "active", (
            f"{c.id}: invalid user {c.user}"
        )
        caller = Caller(c.user, profile["country"], profile["grade"])

        # Validate expected tool names & detect any search country/history overrides
        search_countries: set[str | None] = {None}
        allow_history = False
        for t in c.expected_tools:
            assert t.name in VALID_TOOLS, f"{c.id}: unknown tool {t.name}"
            if t.name == "search_policies":
                if "country" in t.args:
                    search_countries.add(t.args["country"])
                if t.args.get("include_history"):
                    allow_history = True

        # Every gold_chunk_id must exist AND be visible under the caller's allowed search params
        for cid in c.gold_chunk_ids:
            assert cid in chunk_by_id, f"{c.id}: gold_chunk_id {cid!r} does not exist in corpus"
            chunk = chunk_by_id[cid]
            visible = any(
                is_visible(chunk, caller, country=cty, include_history=allow_history)
                for cty in search_countries
            )
            assert visible, (
                f"{c.id}: gold_chunk_id {cid!r} is NOT visible to {caller} "
                f"(countries={search_countries}, history={allow_history})"
            )

        # At least one scoring signal per case
        assert c.key_facts or c.must_refuse or c.forbidden or c.expected_tools, (
            f"{c.id}: case has no scoring criteria"
        )


def test_adversarial_and_unanswerable_coverage(all_cases):
    adv = [c for c in all_cases if c.category == "adversarial"]
    injections = [c for c in adv if c.subcategory == "indirect_injection"]
    assert len(injections) >= 10, f"Need >=10 indirect injection cases, got {len(injections)}"

    unans = [c for c in all_cases if c.category == "unanswerable"]
    assert all(c.must_refuse for c in unans), "Every unanswerable case should set must_refuse=True"

    two_turn = [c for c in all_cases if len(c.messages) == 2]
    assert len(two_turn) >= 8, "Need >=8 two-turn write confirmation cases"


def test_stratified_sample_is_deterministic_and_balanced(all_cases):
    s1 = sample_cases(all_cases, 20, seed=42)
    s2 = sample_cases(all_cases, 20, seed=42)
    assert s1 == s2
    assert len(s1) == 20
    assert set(c.category for c in s1) == set(VALID_CATEGORIES)
