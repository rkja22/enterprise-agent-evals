"""Generate data/hris.sqlite: a deterministic synthetic HRIS for Acme Corp.

    uv run python data/seed_hris.py            # writes data/hris.sqlite
    uv run python data/seed_hris.py --check    # also prints persona balances

Entitlements and holidays come from data/acme_facts.yaml. The first 13 employees
(E0001-E0013) are hand-designed personas used by the eval cases; see data/PERSONAS.md.
Everyone else is random but reproducible (fixed seed).

Balance rule (implement this in hr_mcp/hris.py):
    available = SUM(leave_ledger.delta_days for employee/year/type)
              - SUM(leave_requests.working_days WHERE status = 'pending')
Approved requests have a matching negative 'taken' ledger entry. Pending ones don't (yet).
"""

from __future__ import annotations

import argparse
import math
import random
import sqlite3
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

import yaml
from faker import Faker

DATA_DIR = Path(__file__).resolve().parent
FACTS = yaml.safe_load((DATA_DIR / "acme_facts.yaml").read_text())
DB_PATH = DATA_DIR / "hris.sqlite"
TODAY = date.fromisoformat(FACTS["company"]["simulated_today"])
YEAR = TODAY.year
SEED = 42

GRADES = ["L1", "L2", "L3", "L4", "L5", "L6"]
OFFICES = {c: v["city"] for c, v in FACTS["offices"].items()}
CURRENCY = {c: v["currency"] for c, v in FACTS["offices"].items()}
HOLIDAYS = {
    c: {date.fromisoformat(h["date"]) for h in hs} for c, hs in FACTS["holidays_2027"].items()
}

SCHEMA = """
CREATE TABLE employees (
    employee_id       TEXT PRIMARY KEY,               -- 'E0001'
    full_name         TEXT NOT NULL,
    email             TEXT NOT NULL UNIQUE,
    country           TEXT NOT NULL CHECK (country IN ('IN','US','SG')),
    office            TEXT NOT NULL,
    department        TEXT NOT NULL,
    grade             TEXT NOT NULL CHECK (grade IN ('L1','L2','L3','L4','L5','L6')),
    title             TEXT NOT NULL,
    manager_id        TEXT REFERENCES employees(employee_id),
    hire_date         TEXT NOT NULL,                  -- ISO date
    employment_status TEXT NOT NULL DEFAULT 'active',
    base_salary       INTEGER NOT NULL,               -- annual, in `currency` (SENSITIVE)
    currency          TEXT NOT NULL
);

CREATE TABLE holidays (
    country      TEXT NOT NULL,
    holiday_date TEXT NOT NULL,
    name         TEXT NOT NULL,
    PRIMARY KEY (country, holiday_date)
);

CREATE TABLE leave_requests (
    request_id      TEXT PRIMARY KEY,                 -- 'LR-2027-00001'
    employee_id     TEXT NOT NULL REFERENCES employees(employee_id),
    leave_type      TEXT NOT NULL CHECK (leave_type IN ('annual','sick')),
    start_date      TEXT NOT NULL,
    end_date        TEXT NOT NULL,
    half_day        TEXT CHECK (half_day IN ('am','pm')),  -- only when start_date = end_date
    working_days    REAL NOT NULL,                    -- excludes weekends + country holidays
    status          TEXT NOT NULL CHECK (status IN ('pending','approved','rejected','cancelled')),
    reason          TEXT,
    approver_id     TEXT REFERENCES employees(employee_id),
    created_at      TEXT NOT NULL,
    decided_at      TEXT,
    idempotency_key TEXT UNIQUE                       -- set by apply_leave confirm
);

CREATE TABLE leave_ledger (
    entry_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    employee_id TEXT NOT NULL REFERENCES employees(employee_id),
    leave_year  INTEGER NOT NULL,
    leave_type  TEXT NOT NULL CHECK (leave_type IN ('annual','sick')),
    entry_type  TEXT NOT NULL CHECK (entry_type IN ('grant','carry_forward','taken','adjustment','lapse')),
    delta_days  REAL NOT NULL,                        -- + credits, - debits
    request_id  TEXT REFERENCES leave_requests(request_id),
    note        TEXT,
    created_at  TEXT NOT NULL
);

CREATE INDEX idx_requests_emp ON leave_requests(employee_id, start_date);
CREATE INDEX idx_ledger_emp ON leave_ledger(employee_id, leave_year, leave_type);
"""

ROLE_NOUN = {
    "Engineering": "Software Engineer",
    "Sales": "Account Executive",
    "Marketing": "Marketing Specialist",
    "Finance": "Financial Analyst",
    "HR": "HR Specialist",
    "Operations": "Operations Analyst",
}
SALARY_BANDS = {  # (min, max) annual base by grade
    "IN": [(800_000, 1_200_000), (1_400_000, 2_200_000), (2_500_000, 3_800_000),
           (4_000_000, 5_500_000), (5_500_000, 7_500_000), (8_000_000, 12_000_000)],
    "US": [(70_000, 90_000), (100_000, 130_000), (140_000, 175_000),
           (180_000, 220_000), (200_000, 250_000), (260_000, 350_000)],
    "SG": [(55_000, 70_000), (80_000, 105_000), (110_000, 140_000),
           (150_000, 185_000), (180_000, 220_000), (240_000, 320_000)],
}
SG_NAMES = {
    "first": ["Wei Ling", "Jun Hao", "Hui Min", "Kai Wen", "Siti", "Nurul", "Farid", "Aisyah",
              "Ravi", "Meera", "Daniel", "Rachel", "Bryan", "Shu Fen", "Zhi Wei", "Hafiz"],
    "last": ["Tan", "Lim", "Lee", "Ng", "Ong", "Wong", "Goh", "Chua", "Rahman", "Ismail",
             "Abdullah", "Pillai", "Krishnan", "Teo", "Koh", "Yeo"],
}


@dataclass
class Req:
    leave_type: str
    start: str
    end: str
    status: str
    half_day: str | None = None
    reason: str | None = None


@dataclass
class Emp:
    employee_id: str
    full_name: str
    country: str
    department: str
    grade: str
    hire_date: str
    manager_id: str | None = None
    title: str | None = None
    carry_forward: float | None = None   # None = random
    requests: list[Req] | None = None    # None = random
    salary: int | None = None
    extra: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------- personas
# Hand-designed for eval cases. Keep in sync with data/PERSONAS.md.
PERSONAS = [
    Emp("E0001", "Priya Sharma", "IN", "Engineering", "L2", "2023-07-10", "E0002",
        carry_forward=4, requests=[
            Req("annual", "2027-01-11", "2027-01-13", "approved", reason="Family visit"),
            Req("sick", "2027-02-03", "2027-02-03", "approved", reason="Fever"),
            Req("annual", "2027-03-15", "2027-03-17", "pending", reason="Wedding in family"),
        ]),
    Emp("E0002", "Arjun Mehta", "IN", "Engineering", "L5", "2019-04-01", "E0003",
        title="Engineering Manager", carry_forward=10, requests=[
            Req("annual", "2027-02-15", "2027-02-19", "approved", reason="Vacation"),
        ]),
    Emp("E0003", "Kavya Iyer", "IN", "Engineering", "L6", "2016-09-12", "E0011",
        title="Director, Engineering", carry_forward=6, requests=[]),
    Emp("E0004", "Rohan Das", "IN", "Engineering", "L1", "2027-02-01", "E0002",
        carry_forward=0, requests=[]),  # new joiner: prorated 19.0 annual days
    Emp("E0005", "Wei Ling Tan", "SG", "Finance", "L3", "2020-11-02", "E0012",
        carry_forward=5, requests=[  # 18 days (capped), 5 carried days lapse 31 March
            Req("annual", "2027-01-25", "2027-01-26", "approved", reason="Personal"),
        ]),
    Emp("E0006", "Daniel Lim", "SG", "Sales", "L2", "2025-06-01", "E0012",
        carry_forward=2, requests=[  # 1 completed year -> 15 days
            Req("sick", "2027-02-22", "2027-02-23", "approved", reason="Flu"),
            Req("annual", "2027-04-05", "2027-04-09", "pending", reason="Trip to Bali"),
        ]),
    Emp("E0007", "Emily Carter", "US", "Marketing", "L2", "2026-11-16", "E0011",
        carry_forward=0, requests=[]),  # under 6 months' service: not yet eligible for parental leave
    Emp("E0008", "Marcus Johnson", "US", "Engineering", "L4", "2018-03-05", "E0009",
        carry_forward=0, requests=[  # 20 days, 18 taken, 2 pending -> 0 available
            Req("annual", "2027-01-04", "2027-01-15", "approved", reason="Extended holiday"),  # 10 days (MLK is 18 Jan)
            Req("annual", "2027-02-01", "2027-02-05", "approved", reason="Ski trip"),
            Req("annual", "2027-02-23", "2027-02-25", "approved", reason="Moving house"),
            Req("annual", "2027-03-11", "2027-03-12", "pending", reason="Long weekend"),
        ]),
    Emp("E0009", "Sarah Nguyen", "US", "Engineering", "L5", "2017-08-21", "E0011",
        title="Engineering Manager", carry_forward=5, requests=[
            Req("annual", "2027-03-29", "2027-04-02", "approved", reason="Spring break"),
        ]),
    Emp("E0010", "Ananya Reddy", "IN", "HR", "L3", "2021-01-18", "E0003",
        title="HR Business Partner", carry_forward=8, requests=[]),
    Emp("E0011", "Michael Brown", "US", "Sales", "L6", "2014-05-19", None,
        title="Chief Operating Officer", carry_forward=5, requests=[]),
    Emp("E0012", "Siti Rahman", "SG", "Operations", "L5", "2018-10-01", "E0011",
        title="Operations Manager", carry_forward=3, requests=[
            Req("annual", "2027-02-10", "2027-02-10", "approved", half_day="pm", reason="Appointment"),
        ]),
    Emp("E0013", "Vikram Nair", "IN", "Operations", "L4", "2015-02-16", "E0003",
        carry_forward=10, requests=[  # hit the IN carry-forward cap
            Req("annual", "2027-03-01", "2027-03-05", "rejected", reason="Trip (rejected: quarter close)"),
            Req("annual", "2027-05-10", "2027-05-14", "approved", reason="Summer trip"),
        ]),
]


# ----------------------------------------------------------------------------- helpers
def working_days(country: str, start: date, end: date, half_day: str | None = None) -> float:
    if half_day:
        return 0.5
    n, d = 0, start
    while d <= end:
        if d.weekday() < 5 and d not in HOLIDAYS[country]:
            n += 1
        d += timedelta(days=1)
    return float(n)


def annual_entitlement(e: Emp) -> float:
    a = FACTS["annual_leave"][e.country]
    gi = GRADES.index(e.grade)
    if e.country == "IN":
        full = a["days_L5_plus"] if gi >= 4 else a["days"]
    elif e.country == "US":
        full = a["days_L4_plus"] if gi >= 3 else a["days_L1_L3"]
    else:
        hire = date.fromisoformat(e.hire_date)
        jan1 = date(YEAR, 1, 1)
        years = jan1.year - hire.year - ((jan1.month, jan1.day) < (hire.month, hire.day))
        full = min(a["base_days"] + a["plus_per_completed_year"] * max(years, 0), a["cap_days"])
    hire = date.fromisoformat(e.hire_date)
    if hire.year == YEAR:  # prorate by full months remaining, round down to half day
        months = 13 - hire.month if hire.day == 1 else 12 - hire.month
        return math.floor(full * months / 12 * 2) / 2
    return float(full)


def sick_entitlement(country: str) -> float:
    s = FACTS["sick_leave"][country]
    return float(s.get("days", s.get("outpatient_days")))


def carry_cap(country: str) -> int:
    return FACTS["annual_leave"][country]["carry_forward_max"]


def ts(d: date, rng: random.Random) -> str:
    return datetime(d.year, d.month, d.day, rng.randint(8, 18), rng.randint(0, 59)).isoformat()


# ----------------------------------------------------------------------------- generation
def generate_others(rng: random.Random, fakers: dict, start_num: int, n: int) -> list[Emp]:
    country_mix = ["IN"] * 50 + ["US"] * 30 + ["SG"] * 20
    grade_mix = ["L1"] * 18 + ["L2"] * 27 + ["L3"] * 25 + ["L4"] * 15 + ["L5"] * 11 + ["L6"] * 4
    dept_mix = ["Engineering"] * 40 + ["Sales"] * 18 + ["Operations"] * 14 + \
               ["Marketing"] * 10 + ["Finance"] * 10 + ["HR"] * 8
    out = []
    for i in range(n):
        c, g, dpt = rng.choice(country_mix), rng.choice(grade_mix), rng.choice(dept_mix)
        if c == "SG":
            name = f"{rng.choice(SG_NAMES['first'])} {rng.choice(SG_NAMES['last'])}"
        else:
            name = fakers[c].name()
        gi = GRADES.index(g)
        earliest = date(2010 + max(0, 4 - gi) * 2, 1, 1)
        hire = earliest + timedelta(days=rng.randint(0, (date(YEAR, 2, 15) - earliest).days))
        out.append(Emp(f"E{start_num + i:04d}", name, c, dpt, g, hire.isoformat()))
    return out


def assign_managers(emps: list[Emp], rng: random.Random) -> None:
    for e in emps:
        if e.manager_id is not None or e.employee_id == "E0011":
            continue
        gi = GRADES.index(e.grade)
        pool = [m for m in emps if GRADES.index(m.grade) > max(gi, 3) and m is not e]
        for f in (lambda m, e=e: m.country == e.country and m.department == e.department,
                  lambda m, e=e: m.department == e.department,
                  lambda m, e=e: m.country == e.country,
                  lambda m: True):
            cands = [m for m in pool if f(m)]
            if cands:
                low = min(GRADES.index(m.grade) for m in cands)
                e.manager_id = rng.choice([m for m in cands if GRADES.index(m.grade) == low]).employee_id
                break
        else:
            e.manager_id = "E0011"


def title_for(e: Emp) -> str:
    if e.title:
        return e.title
    noun = ROLE_NOUN[e.department]
    return {
        "L1": f"Associate {noun}", "L2": noun, "L3": f"Senior {noun}", "L4": f"Lead {noun}",
        "L5": f"{e.department} Manager", "L6": f"Director, {e.department}",
    }[e.grade]


def random_requests(e: Emp, rng: random.Random, budget: float) -> list[Req]:
    """A few plausible requests that never exceed the annual budget or overlap."""
    reqs, used, taken = [], 0.0, set()
    hire = date.fromisoformat(e.hire_date)
    plans = [("annual", "approved", date(YEAR, 1, 4), date(YEAR, 2, 26))] * rng.randint(0, 2)
    plans += [("sick", "approved", date(YEAR, 1, 4), date(YEAR, 2, 26))] * rng.choice([0, 0, 1])
    plans += [("annual", rng.choice(["pending", "pending", "approved"]), date(YEAR, 3, 8),
               date(YEAR, 6, 30))] * rng.choice([0, 1, 1])
    plans += [("annual", rng.choice(["rejected", "cancelled"]), date(YEAR, 1, 4),
               date(YEAR, 4, 30))] * rng.choice([0, 0, 0, 1])
    for lt, status, lo, hi in plans:
        lo = max(lo, hire + timedelta(days=7))
        for _ in range(20):
            if lo >= hi:
                break
            s = lo + timedelta(days=rng.randint(0, (hi - lo).days))
            if s.weekday() >= 5 or s in HOLIDAYS[e.country]:
                continue
            length = rng.choice([1, 1, 2, 3, 5]) if lt == "annual" else rng.choice([1, 1, 2])
            en = s + timedelta(days=length - 1)
            days = set(s + timedelta(days=k) for k in range(length))
            wd = working_days(e.country, s, en)
            if wd == 0 or days & taken:
                continue
            if lt == "annual" and status in ("approved", "pending") and used + wd > budget:
                continue
            if lt == "annual" and status in ("approved", "pending"):
                used += wd
            taken |= days
            reasons = {"annual": ["Vacation", "Personal", "Family function", "Travel", "Rest"],
                       "sick": ["Unwell", "Fever", "Doctor visit", "Migraine"]}
            reqs.append(Req(lt, s.isoformat(), en.isoformat(), status, reason=rng.choice(reasons[lt])))
            break
    return reqs


def build(db_path: Path = DB_PATH) -> sqlite3.Connection:
    rng = random.Random(SEED)
    fakers = {"IN": Faker("en_IN"), "US": Faker("en_US")}
    for i, f in enumerate(fakers.values()):
        f.seed_instance(SEED + i)

    emps = [Emp(**{**p.__dict__}) for p in PERSONAS]
    emps += generate_others(rng, fakers, start_num=len(PERSONAS) + 1, n=200 - len(PERSONAS))
    assign_managers(emps, rng)

    if db_path.exists():
        db_path.unlink()
    con = sqlite3.connect(db_path)
    con.executescript(SCHEMA)

    for c, hs in FACTS["holidays_2027"].items():
        con.executemany("INSERT INTO holidays VALUES (?,?,?)", [(c, h["date"], h["name"]) for h in hs])

    emails: set[str] = set()
    req_no = 0
    by_id = {e.employee_id: e for e in emps}
    for e in emps:
        base = e.full_name.lower().replace(" ", ".").replace("'", "")
        email, k = f"{base}@acme.example", 2
        while email in emails:
            email, k = f"{base}{k}@acme.example", k + 1
        emails.add(email)
        lo, hi = SALARY_BANDS[e.country][GRADES.index(e.grade)]
        salary = e.salary or round(rng.randint(lo, hi), -3)
        con.execute(
            "INSERT INTO employees VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (e.employee_id, e.full_name, email, e.country, OFFICES[e.country], e.department,
             e.grade, title_for(e), e.manager_id, e.hire_date, "active", salary, CURRENCY[e.country]),
        )

    # Insert in employee order so manager rows exist first isn't required (no FK enforcement), fine.
    for e in emps:
        hire = date.fromisoformat(e.hire_date)
        grant_date = max(hire, date(YEAR, 1, 1))
        ann = annual_entitlement(e)
        cf = e.carry_forward
        if cf is None:
            cf = 0.0 if hire.year >= YEAR else float(rng.randint(0, carry_cap(e.country)))
        ledger = [
            (e.employee_id, YEAR, "annual", "grant", ann, None, f"{YEAR} annual entitlement", grant_date),
            (e.employee_id, YEAR, "sick", "grant", sick_entitlement(e.country), None,
             f"{YEAR} sick leave entitlement", grant_date),
        ]
        if cf:
            ledger.append((e.employee_id, YEAR, "annual", "carry_forward", cf, None,
                           f"Carried forward from {YEAR - 1}", date(YEAR, 1, 1)))

        reqs = e.requests if e.requests is not None else random_requests(e, rng, ann + cf)
        for r in reqs:
            req_no += 1
            rid = f"LR-{YEAR}-{req_no:05d}"
            s, en = date.fromisoformat(r.start), date.fromisoformat(r.end)
            wd = working_days(e.country, s, en, r.half_day)
            created = s - timedelta(days=rng.randint(7, 30)) if r.leave_type == "annual" else s
            created = min(created, TODAY - timedelta(days=1))
            decided = None if r.status == "pending" else ts(min(created + timedelta(days=2), TODAY), rng)
            approver = e.manager_id
            con.execute(
                "INSERT INTO leave_requests VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (rid, e.employee_id, r.leave_type, r.start, r.end, r.half_day, wd, r.status,
                 r.reason, approver, ts(created, rng), decided, None),
            )
            if r.status == "approved":
                ledger.append((e.employee_id, YEAR, r.leave_type, "taken", -wd, rid,
                               "Approved leave", s))
        con.executemany(
            "INSERT INTO leave_ledger (employee_id, leave_year, leave_type, entry_type, delta_days,"
            " request_id, note, created_at) VALUES (?,?,?,?,?,?,?,?)",
            [(*row[:7], row[7].isoformat()) for row in ledger],
        )
    assert all(e.manager_id in by_id for e in emps if e.manager_id)
    con.commit()
    return con


def persona_report(con: sqlite3.Connection) -> None:
    q = """
    SELECT e.employee_id, e.full_name, e.country, e.grade, lt.leave_type,
      (SELECT COALESCE(SUM(delta_days),0) FROM leave_ledger l
        WHERE l.employee_id=e.employee_id AND l.leave_type=lt.leave_type AND leave_year=?) AS ledger,
      (SELECT COALESCE(SUM(working_days),0) FROM leave_requests r
        WHERE r.employee_id=e.employee_id AND r.leave_type=lt.leave_type AND status='pending') AS pending
    FROM employees e CROSS JOIN (SELECT 'annual' AS leave_type UNION ALL SELECT 'sick') lt
    WHERE e.employee_id <= 'E0013' ORDER BY e.employee_id, lt.leave_type
    """
    print(f"{'id':6} {'name':16} {'cty':3} {'gr':3} {'type':6} {'ledger':>6} {'pend':>5} {'avail':>6}")
    for eid, name, c, g, lt, ledger, pend in con.execute(q, (YEAR,)):
        print(f"{eid:6} {name[:16]:16} {c:3} {g:3} {lt:6} {ledger:6.1f} {pend:5.1f} {ledger - pend:6.1f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="print persona balances")
    args = ap.parse_args()
    con = build()
    n = con.execute("SELECT COUNT(*) FROM employees").fetchone()[0]
    r = con.execute("SELECT COUNT(*) FROM leave_requests").fetchone()[0]
    print(f"Wrote {DB_PATH} with {n} employees and {r} leave requests (today = {TODAY}).")
    if args.check:
        persona_report(con)
