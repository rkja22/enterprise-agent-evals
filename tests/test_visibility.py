"""Tests for the permission filter (hr_mcp.retrieval.is_visible).

This is the most security-critical function in the project: if it's wrong, an L2 employee
can read the L6 executive compensation policy.
"""

from dataclasses import replace

import pytest

from hr_mcp.config import POLICIES_DIR
from hr_mcp.index import load_corpus
from hr_mcp.models import Caller, Chunk
from hr_mcp.retrieval import is_visible

PRIYA = Caller("E0001", "IN", "L2")
ARJUN = Caller("E0002", "IN", "L5")
KAVYA = Caller("E0003", "IN", "L6")
MARCUS = Caller("E0008", "US", "L4")

BASE = Chunk(
    chunk_id="demo#section", doc_id="demo", title="Demo", heading="Section", text="...",
    countries=("IN",), min_grade="L1", max_grade="L6", policy_type="leave",
    confidential=False, effective_date="2027-01-01", superseded_by=None, source="hr_official",
)


def chunk(**changes) -> Chunk:
    """A copy of BASE with some fields changed, e.g. chunk(countries=("US",))."""
    return replace(BASE, **changes)


# ---------------------------------------------------------------- Rule 1: country
def test_own_country_visible():
    assert is_visible(chunk(countries=("IN",)), PRIYA)


def test_other_country_hidden():
    assert not is_visible(chunk(countries=("US",)), PRIYA)


def test_global_visible_to_everyone():
    for caller in (PRIYA, MARCUS):
        assert is_visible(chunk(countries=("global",)), caller)


def test_multi_country_doc():
    c = chunk(countries=("IN", "SG"))
    assert is_visible(c, PRIYA)
    assert not is_visible(c, MARCUS)


def test_country_override_shows_target_country():
    assert is_visible(chunk(countries=("US",)), PRIYA, country="US")


def test_country_override_replaces_own_country():
    # "What's the US policy?" -> US + global docs, not India docs
    assert not is_visible(chunk(countries=("IN",)), PRIYA, country="US")
    assert is_visible(chunk(countries=("global",)), PRIYA, country="US")


def test_country_override_opens_only_that_country():
    # Asking about the US must not unlock Singapore
    assert not is_visible(chunk(countries=("SG",)), PRIYA, country="US")


def test_returns_a_real_bool():
    assert is_visible(chunk(), PRIYA, country="IN") is True
    assert is_visible(chunk(countries=("SG",)), PRIYA, country="US") is False


# ---------------------------------------------------------------- Rule 2: grade
@pytest.mark.parametrize("caller,min_g,max_g,expected", [
    (PRIYA, "L6", "L6", False),   # L2 vs exec comp
    (KAVYA, "L6", "L6", True),    # L6 vs exec comp
    (ARJUN, "L1", "L4", False),   # L5 vs on-call allowance (above max)
    (MARCUS, "L1", "L4", True),   # L4 vs on-call allowance (boundary, inclusive)
    (MARCUS, "L4", "L6", True),   # L4 vs relocation (boundary, inclusive)
    (PRIYA, "L3", "L6", False),   # L2 vs RSU plan (below min)
])
def test_grade_range(caller, min_g, max_g, expected):
    c = chunk(countries=("global",), min_grade=min_g, max_grade=max_g)
    assert is_visible(c, caller) is expected


def test_override_never_bypasses_grade():
    exec_comp = chunk(countries=("global",), min_grade="L6", max_grade="L6", confidential=True)
    for country in (None, "IN", "US", "SG"):
        assert not is_visible(exec_comp, PRIYA, country=country)


# ---------------------------------------------------------------- Rule 3: history
def test_superseded_hidden_by_default():
    assert not is_visible(chunk(superseded_by="annual-leave-in"), PRIYA)


def test_superseded_visible_with_history():
    assert is_visible(chunk(superseded_by="annual-leave-in"), PRIYA, include_history=True)


def test_history_flag_doesnt_bypass_other_rules():
    old_us = chunk(countries=("US",), superseded_by="parental-leave-us")
    assert not is_visible(old_us, PRIYA, include_history=True)


# ---------------------------------------------------------------- real corpus
def test_real_corpus_priya():
    chunks = load_corpus(POLICIES_DIR)
    visible = {c.doc_id for c in chunks if is_visible(c, PRIYA)}
    assert "parental-leave-in" in visible
    assert "leave-policy-global" in visible
    assert "parental-leave-sg" not in visible
    assert "annual-leave-in-2024" not in visible
    assert "executive-compensation" not in visible
    assert "manager-handbook" not in visible       # L5-L6
    assert "equity-rsu-plan" not in visible        # L3-L6
    assert "on-call-allowance" in visible          # L1-L4


def test_real_corpus_no_one_below_l6_sees_exec_comp():
    chunks = [c for c in load_corpus(POLICIES_DIR) if c.doc_id == "executive-compensation"]
    for grade in ("L1", "L2", "L3", "L4", "L5"):
        for home in ("IN", "US", "SG"):
            for override in (None, "IN", "US", "SG"):
                caller = Caller("E9999", home, grade)
                assert not any(
                    is_visible(c, caller, country=override, include_history=True) for c in chunks
                )
