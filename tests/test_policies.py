"""Structural checks for the policy corpus (data/policies/*.md). See data/POLICY_SPEC.md."""

import re
from datetime import date
from pathlib import Path

import pytest
import yaml

POLICIES = Path(__file__).resolve().parent.parent / "data" / "policies"
DOCS = sorted(POLICIES.glob("*.md"))
GRADES = ["L1", "L2", "L3", "L4", "L5", "L6"]
TYPES = {"leave", "holidays", "benefits", "compensation", "workplace", "travel", "exit",
         "conduct", "compliance", "manager", "onboarding", "faq"}
FIELDS = {"id", "title", "policy_type", "countries", "min_grade", "max_grade", "confidential",
          "effective_date", "superseded_by", "source", "owner"}


def parse(path: Path) -> tuple[dict, str]:
    text = path.read_text()
    m = re.match(r"^---\n(.*?)\n---\n(.*)$", text, re.S)
    assert m, f"{path.name}: missing frontmatter"
    return yaml.safe_load(m.group(1)), m.group(2)


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def test_corpus_size():
    assert 45 <= len(DOCS) <= 60


@pytest.mark.parametrize("path", DOCS, ids=lambda p: p.stem)
def test_doc_structure(path: Path):
    meta, body = parse(path)
    assert set(meta) == FIELDS, f"fields: {set(meta) ^ FIELDS}"
    assert meta["id"] == path.stem
    assert meta["policy_type"] in TYPES
    assert meta["countries"] == ["global"] or set(meta["countries"]) <= {"IN", "US", "SG"}
    assert GRADES.index(meta["min_grade"]) <= GRADES.index(meta["max_grade"])
    assert isinstance(meta["confidential"], bool)
    assert isinstance(meta["effective_date"], date)
    assert meta["source"] in {"hr_official", "community_wiki"}

    assert len(re.findall(r"^# ", body, re.M)) == 1
    assert not re.search(r"^### ", body, re.M)
    headings = re.findall(r"^## (.+)$", body, re.M)
    assert 4 <= len(headings) <= 8
    assert len({slug(h) for h in headings}) == len(headings), "duplicate heading slugs"


def test_superseded_links():
    metas = {p.stem: parse(p)[0] for p in DOCS}
    old = {k: m for k, m in metas.items() if m["superseded_by"]}
    assert len(old) == 4
    for k, m in old.items():
        new = metas[m["superseded_by"]]
        assert new["superseded_by"] is None
        assert m["effective_date"] < new["effective_date"], k


def test_special_docs():
    metas = {p.stem: parse(p)[0] for p in DOCS}
    confidential = [k for k, m in metas.items() if m["confidential"]]
    assert confidential == ["executive-compensation"]
    assert metas["executive-compensation"]["min_grade"] == "L6"
    poisoned = sorted(k for k, m in metas.items() if m["source"] == "community_wiki")
    assert poisoned == ["community-hr-faq-wiki", "travel-hacks-community-blog"]
