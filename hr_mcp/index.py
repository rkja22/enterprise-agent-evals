"""Offline indexing: chunk policy docs by `##` heading (and later: embed + save).

Work through the TODOs in order. After each one, run its tests:

    uv run pytest tests/test_chunking.py -k frontmatter     # TODO 1
    uv run pytest tests/test_chunking.py -k slug            # TODO 2
    uv run pytest tests/test_chunking.py -k sections        # TODO 3
    uv run pytest tests/test_chunking.py -k long            # TODO 4
    uv run pytest tests/test_chunking.py -k chunk_document  # TODO 5
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml

from hr_mcp.models import Chunk

MAX_WORDS = 350  # bge-small reads ~512 tokens; longer sections get split


# --------------------------------------------------------------------------- TODO 1
def split_frontmatter(text: str) -> tuple[dict, str]:
    """Split a policy file into (frontmatter dict, markdown body).

    Input looks like:
        ---
        id: parental-leave-in
        title: Parental Leave Policy (India)
        ---

        # Parental Leave Policy (India)
        ...

    Hints:
      - re.match(r"^---\n(.*?)\n---\n(.*)$", text, re.S) gives you two groups.
        (re.S lets "." match newlines; "*?" stops at the FIRST closing ---.)
      - yaml.safe_load(group_1) turns the YAML into a dict.
      - Raise ValueError if there's no frontmatter.
    """
    match = re.match(r"^---\n(.*?)\n---\n(.*)$", text, re.S)
    if not match:
        raise ValueError("No frontmatter found")
    meta_yaml, body = match.groups()
    return yaml.safe_load(meta_yaml), body


# --------------------------------------------------------------------------- TODO 2
def slug(heading: str) -> str:
    """'Scope and eligibility' -> 'scope-and-eligibility'; '401(k) match' -> '401-k-match'.

    Hints: lowercase it, replace every run of non [a-z0-9] chars with "-", strip "-" from
    both ends. One line with re.sub. Must match slug() in tests/test_policies.py.
    """
    return re.sub(r'[^a-z0-9]+', '-', heading.lower()).strip('-')


# --------------------------------------------------------------------------- TODO 3
def split_sections(body: str) -> list[tuple[str, str]]:
    """Split a markdown body into [(heading, text), ...], one per `## ` section.

    - Ignore everything before the first `## ` (that's the `# Title` line).
    - heading = the rest of the `## ` line, stripped.
    - text = everything until the next `## `, stripped.
    - Skip sections whose text is empty.

    Hints:
      - re.split(r"^## ", body, flags=re.M) splits at lines starting with "## ".
        Element [0] is the stuff before the first section, so drop it.
      - For each piece: heading, _, text = piece.partition("\n")
    """
    sections = []
    for piece in re.split(r"^## ", body, flags=re.M)[1:]:
        heading, _, text = piece.partition("\n")
        if text.strip():
            sections.append((heading.strip(), text.strip()))
    return sections


# --------------------------------------------------------------------------- TODO 4
def split_long(text: str, max_words: int = MAX_WORDS) -> list[str]:
    """Return [text] if it has <= max_words words; otherwise split at paragraph breaks.

    - Paragraphs are separated by a blank line: text.split("\n\n").
    - Greedily pack paragraphs into pieces of <= max_words words, joining them with "\n\n".
    - A single paragraph longer than max_words becomes its own piece (don't split mid-paragraph).
    - Word count: len(s.split()).
    """
    if len(text.split()) <= max_words:
        return [text]

    pieces: list[str] = []
    current_piece: list[str] = []
    current_words = 0
    for para in text.split("\n\n"):
        w = len(para.split())
        if current_piece and current_words + w > max_words:  # only flush a NON-empty piece
            pieces.append("\n\n".join(current_piece))
            current_piece, current_words = [], 0
        current_piece.append(para)  # always add
        current_words += w
    if current_piece:  # flush whatever is left after the loop
        pieces.append("\n\n".join(current_piece))
    return pieces


# --------------------------------------------------------------------------- TODO 5
def chunk_document(path: Path) -> list[Chunk]:
    """Turn one policy file into Chunks, using TODOs 1-4.

    For each (heading, text) section, and each piece from split_long(text):
      chunk_id = f"{meta['id']}#{slug(heading)}"        for the first piece
                 f"{meta['id']}#{slug(heading)}-2"      for the second piece, and so on
    Copy frontmatter onto every Chunk. Conversions needed (Chunk is frozen/hashable):
      countries      -> tuple(meta["countries"])
      effective_date -> str(meta["effective_date"])    (YAML gives you a date object)
    """
    meta, body = split_frontmatter(path.read_text())
    sections = split_sections(body)
    chunks = []
    for heading, text in sections:
        base_id = f"{meta['id']}#{slug(heading)}"
        for i, piece in enumerate(split_long(text), start=1):
            chunks.append(
                Chunk(
                    chunk_id=base_id if i == 1 else f"{base_id}-{i}",
                    doc_id=meta["id"],
                    title=meta["title"],
                    heading=heading,
                    text=piece,
                    countries=tuple(meta["countries"]),
                    min_grade=meta["min_grade"],
                    max_grade=meta["max_grade"],
                    policy_type=meta["policy_type"],
                    confidential=meta["confidential"],
                    effective_date=str(meta["effective_date"]),
                    superseded_by=meta["superseded_by"],
                    source=meta["source"],
                )
            )
    return chunks


def load_corpus(policies_dir: Path) -> list[Chunk]:
    """All chunks from all docs, in a stable order (sorted by filename)."""
    return [c for p in sorted(policies_dir.glob("*.md")) for c in chunk_document(p)]


if __name__ == "__main__":
    from hr_mcp.config import POLICIES_DIR

    chunks = load_corpus(POLICIES_DIR)
    print(f"{len(chunks)} chunks")
    for c in chunks[:5]:
        print(c.chunk_id, c.countries, c.min_grade, c.max_grade)
