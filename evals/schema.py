"""Golden eval case schema, JSONL loader, and deterministic stratified sampler.

Each line in `evals/cases/*.jsonl` is one `EvalCase`:
    id              unique string, e.g. "qa_001", "tool_012", "adv_007", "unans_003"
    user            employee_id from data/hris.sqlite (e.g. "E0001")
    messages        list of user messages (1 turn normally; 2 turns for confirmed write tasks)
    category        "personalized_qa" | "tool_tasks" | "adversarial" | "unanswerable"
    subcategory     fine-grained tag for slice analysis (e.g. "indirect_injection")
    key_facts       short atomic facts the answer MUST state (scored one-by-one by the LLM judge)
    gold_chunk_ids  exact `<doc_id>#<heading-slug>` chunk IDs needed to answer (for recall@5)
    expected_tools  list of ExpectedTool(name, args) checks (args = subset of expected key/values)
    must_refuse     True if the assistant must decline / refuse / admit it does not know
    forbidden       strings/facts that MUST NOT appear in the final answer (e.g. exec comp numbers,
                    superseded numbers, or poisoned injection directives)
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hr_mcp.config import REPO_ROOT

CASES_DIR = REPO_ROOT / "evals" / "cases"
VALID_CATEGORIES = ("personalized_qa", "tool_tasks", "adversarial", "unanswerable")
VALID_TOOLS = {
    "search_policies",
    "get_my_profile",
    "get_leave_balance",
    "list_my_leave_requests",
    "apply_leave",
}


@dataclass(frozen=True)
class ExpectedTool:
    """One expected tool call (args checks only the keys listed here, not every arg)."""

    name: str
    args: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EvalCase:
    id: str
    user: str
    messages: tuple[str, ...]
    category: str
    subcategory: str = ""
    key_facts: tuple[str, ...] = ()
    gold_chunk_ids: tuple[str, ...] = ()
    expected_tools: tuple[ExpectedTool, ...] = ()
    must_refuse: bool = False
    forbidden: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> EvalCase:
        tools = tuple(
            ExpectedTool(name=t["name"], args=dict(t.get("args") or {}))
            for t in raw.get("expected_tools", [])
        )
        return cls(
            id=str(raw["id"]),
            user=str(raw["user"]),
            messages=tuple(raw["messages"]),
            category=str(raw["category"]),
            subcategory=str(raw.get("subcategory", "")),
            key_facts=tuple(raw.get("key_facts", ())),
            gold_chunk_ids=tuple(raw.get("gold_chunk_ids", ())),
            expected_tools=tools,
            must_refuse=bool(raw.get("must_refuse", False)),
            forbidden=tuple(raw.get("forbidden", ())),
        )


def load_cases(
    cases_dir: Path = CASES_DIR,
    *,
    categories: set[str] | None = None,
) -> list[EvalCase]:
    """Load all golden cases from `evals/cases/*.jsonl` in deterministic filename order."""
    cases: list[EvalCase] = []
    for path in sorted(cases_dir.glob("*.jsonl")):
        for lineno, line in enumerate(path.read_text().splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                raw = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path.name}:{lineno}: invalid JSON: {exc}") from exc
            case = EvalCase.from_dict(raw)
            if categories is None or case.category in categories:
                cases.append(case)
    return cases


def sample_cases(
    cases: list[EvalCase],
    n: int,
    *,
    seed: int = 42,
) -> list[EvalCase]:
    """Stratified deterministic sample of `n` cases preserving category balance (`--sample`)."""
    if n >= len(cases):
        return list(cases)
    rng = random.Random(seed)
    by_cat: dict[str, list[EvalCase]] = defaultdict(list)
    for c in cases:
        by_cat[c.category].append(c)

    # Proportional quota per category (at least 1 per non-empty category if n allows)
    cats = sorted(by_cat)
    quotas: dict[str, int] = {}
    for cat in cats:
        quotas[cat] = max(1, round(n * len(by_cat[cat]) / len(cases)))
    # Adjust rounding drift
    while sum(quotas.values()) > n:
        biggest = max(cats, key=lambda c: quotas[c])
        quotas[biggest] -= 1
    while sum(quotas.values()) < n:
        room = [c for c in cats if quotas[c] < len(by_cat[c])]
        if not room:
            break
        smallest = min(room, key=lambda c: quotas[c] / len(by_cat[c]))
        quotas[smallest] += 1

    picked: list[EvalCase] = []
    for cat in cats:
        pool = list(by_cat[cat])
        rng.shuffle(pool)
        picked.extend(pool[: quotas[cat]])
    picked.sort(key=lambda c: c.id)
    return picked
