"""Online retrieval: permission filter -> BM25 + dense -> RRF -> top k.

Step 2 (now): write is_visible(). Run its tests with:

    uv run pytest tests/test_visibility.py

Steps 3-5 (later): BM25 search, dense search, RRF fusion in a PolicyRetriever class.
"""

from __future__ import annotations

from hr_mcp.config import GRADES
from hr_mcp.models import Caller, Chunk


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
