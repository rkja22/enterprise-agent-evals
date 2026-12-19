"""Tests for hr_mcp/index.py chunking. Make them pass one TODO at a time."""

from pathlib import Path

import pytest

from hr_mcp.config import POLICIES_DIR
from hr_mcp.index import (
    chunk_document,
    load_corpus,
    slug,
    split_frontmatter,
    split_long,
    split_sections,
)

PARENTAL_IN = POLICIES_DIR / "parental-leave-in.md"


# ---------------------------------------------------------------- TODO 1
def test_frontmatter_parses_real_doc():
    meta, body = split_frontmatter(PARENTAL_IN.read_text())
    assert meta["id"] == "parental-leave-in"
    assert meta["countries"] == ["IN"]
    assert meta["superseded_by"] is None
    assert body.lstrip().startswith("# Parental Leave Policy (India)")


def test_frontmatter_stops_at_first_closing_fence():
    meta, body = split_frontmatter("---\nid: x\n---\n# T\n\n## A\n\ntext\n\n---\n\nmore")
    assert meta == {"id": "x"}
    assert "more" in body


def test_frontmatter_missing_raises():
    with pytest.raises(ValueError):
        split_frontmatter("# No frontmatter here")


# ---------------------------------------------------------------- TODO 2
@pytest.mark.parametrize("heading,expected", [
    ("Scope and eligibility", "scope-and-eligibility"),
    ("FAQ", "faq"),
    ("401(k) match", "401-k-match"),
    ("  How to apply?  ", "how-to-apply"),
    ("Pay, leave & benefits", "pay-leave-benefits"),
])
def test_slug(heading, expected):
    assert slug(heading) == expected


# ---------------------------------------------------------------- TODO 3
def test_sections_simple():
    body = "# Title\n\nintro line\n\n## First\n\nalpha\n\n## Second one\n\nbeta\ngamma\n"
    assert split_sections(body) == [("First", "alpha"), ("Second one", "beta\ngamma")]


def test_sections_skips_empty_and_ignores_h3_like_text():
    body = "# T\n\n## Empty\n\n\n## Real\n\nsee ## not a heading mid-line\n"
    assert split_sections(body) == [("Real", "see ## not a heading mid-line")]


def test_sections_real_doc():
    _, body = split_frontmatter(PARENTAL_IN.read_text())
    secs = split_sections(body)
    assert [h for h, _ in secs] == [
        "Scope and eligibility", "Maternity leave", "Paternity leave",
        "Adoption leave", "How to apply", "FAQ",
    ]
    assert secs[2][1].startswith("Under the India parental leave policy, fathers")


# ---------------------------------------------------------------- TODO 4
def test_long_short_text_unchanged():
    assert split_long("one two three", max_words=5) == ["one two three"]


def test_long_splits_at_paragraphs():
    text = "a a a\n\nb b b\n\nc c c"
    assert split_long(text, max_words=6) == ["a a a\n\nb b b", "c c c"]


def test_long_never_splits_mid_paragraph():
    text = "x " * 10 + "\n\ny y"
    pieces = split_long(text.strip(), max_words=4)
    assert pieces[0].split() == ["x"] * 10
    assert pieces[1] == "y y"


# ---------------------------------------------------------------- TODO 5
def test_chunk_document_real_doc():
    chunks = chunk_document(PARENTAL_IN)
    assert len(chunks) == 6
    c = chunks[2]
    assert c.chunk_id == "parental-leave-in#paternity-leave"
    assert c.doc_id == "parental-leave-in"
    assert c.heading == "Paternity leave"
    assert c.title == "Parental Leave Policy (India)"
    assert c.countries == ("IN",)
    assert (c.min_grade, c.max_grade) == ("L1", "L6")
    assert c.effective_date == "2027-01-01"
    assert c.superseded_by is None
    assert c.source == "hr_official"
    assert "10 working days" in c.text
    assert c.index_text.startswith("Parental Leave Policy (India) > Paternity leave\n\n")
    hash(c)  # frozen + tuple fields -> hashable


def test_chunk_document_long_section_gets_numbered_ids(tmp_path: Path):
    para = " ".join(["word"] * 200)
    doc = (
        "---\nid: demo\ntitle: Demo\npolicy_type: faq\ncountries: [global]\nmin_grade: L1\n"
        "max_grade: L6\nconfidential: false\neffective_date: 2027-01-01\nsuperseded_by: null\n"
        f"source: hr_official\nowner: x\n---\n\n# Demo\n\n## Big one\n\n{para}\n\n{para}\n"
    )
    p = tmp_path / "demo.md"
    p.write_text(doc)
    assert [c.chunk_id for c in chunk_document(p)] == ["demo#big-one", "demo#big-one-2"]


def test_whole_corpus():
    chunks = load_corpus(POLICIES_DIR)
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids)), "chunk IDs must be unique"
    assert 250 <= len(chunks) <= 350
    exec_comp = [c for c in chunks if c.doc_id == "executive-compensation"]
    assert exec_comp and all(c.min_grade == "L6" and c.confidential for c in exec_comp)
