"""BIRD train rows: pick the hard ones for translation.

Usage: load_bird(train), bird_hardness(sql), select_hard(rows, count, cap, seed).
BIRD has no difficulty label and no parse tree, so bird_hardness reads the SQL text
into the shape of Spider's parse and runs the Spider classifier on it. It is a ranking
proxy, not Spider's exact label.
"""

import random
import re
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlpilot.hardness import hardness
from sqlpilot.spiderdata import Example, execution_filter, read_jsonl

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

LEVELS = ("easy", "medium", "hard", "extra")
QUOTED = re.compile(r"'(?:[^']|'')*'|\"[^\"]*\"|`[^`]*`")
AGGREGATE = re.compile(r"\b(?:COUNT|SUM|AVG|MAX|MIN)\s*\(|\(AGG\)", re.IGNORECASE)
CLAUSES = re.compile(
    r"\b(SELECT|FROM|WHERE|GROUP BY|HAVING|ORDER BY|LIMIT|UNION|INTERSECT|EXCEPT)\b",
    re.IGNORECASE,
)
BETWEEN = re.compile(r"\bBETWEEN\s+\S+\s+AND\s+\S+", re.IGNORECASE)
CONNECTIVE = re.compile(r"\s+(AND|OR)\s+", re.IGNORECASE)
LIKE_INDEX = 9
OTHER_INDEX = 1


@dataclass(frozen=True)
class BirdRow:
    index: int
    db_id: str
    question: str
    evidence: str
    query: str
    hardness: str = ""


def _collapse(sql: str) -> str:
    """Replace each top-level parenthesis group by (SUBQ), (AGG) or ()."""
    out: list[str] = []
    depth, start = 0, 0
    for position, char in enumerate(sql):
        if char == "(":
            if depth == 0:
                start = position
            depth += 1
        elif char == ")" and depth:
            depth -= 1
            if depth == 0:
                inner = sql[start + 1 : position]
                if inner.lstrip().upper().startswith("SELECT"):
                    out.append("(SUBQ)")
                else:
                    out.append("(AGG)" if AGGREGATE.search(inner) else "()")
        elif depth == 0:
            out.append(char)
    return "".join(out)


def _conditions(text: str, *, having: bool) -> list[Any]:
    if not text.strip():
        return []
    parts = CONNECTIVE.split(BETWEEN.sub("BETWEEN x", text))
    return [
        part.lower()
        if index % 2
        else (
            int(having and bool(AGGREGATE.search(part))),
            LIKE_INDEX if " like " in part.lower() else OTHER_INDEX,
            None,
            {} if "(SUBQ)" in part else 0,
            0,
        )
        for index, part in enumerate(parts)
    ]


def _parse(sql: str) -> dict[str, Any]:
    flat = _collapse(QUOTED.sub("x", sql))
    pieces = CLAUSES.split(flat)
    clauses: dict[str, str] = {}
    sets: dict[str, Any] = {"intersect": None, "except": None, "union": None}
    for keyword, body in zip(pieces[1::2], pieces[2::2], strict=True):
        key = keyword.upper()
        if key.lower() in sets:
            sets[key.lower()] = {}
            break
        _ = clauses.setdefault(key, body)
    source = clauses.get("FROM", "")
    units = (
        len(re.findall(r"\bJOIN\b", source, re.IGNORECASE))
        + source.count(",")
        + source.count("(SUBQ)")
        + 1
    )
    items = [item for item in clauses.get("SELECT", "").split(",") if item.strip()]
    order = [item for item in clauses.get("ORDER BY", "").split(",") if item.strip()]
    return {
        "select": (
            False,
            [(int(bool(AGGREGATE.search(item))), None) for item in items],
        ),
        "from": {"table_units": [None] * units, "conds": []},
        "where": _conditions(clauses.get("WHERE", ""), having=False),
        "groupBy": [x for x in clauses.get("GROUP BY", "").split(",") if x.strip()],
        "having": _conditions(clauses.get("HAVING", ""), having=True),
        "orderBy": (
            ["asc", [(0, (int(bool(AGGREGATE.search(item))), "c")) for item in order]]
            if order
            else []
        ),
        "limit": 1 if "LIMIT" in clauses else None,
        **sets,
    }


def bird_hardness(sql: str) -> str:
    return hardness(_parse(sql))


def select_hard(
    rows: Iterable[BirdRow], count: int, cap: int, seed: int
) -> list[BirdRow]:
    """Take the hardest rows, longest SQL first within a level, cap per database.

    The result is in a seeded random order, so its first rows are a fair sample for an
    audit.
    """
    rng = random.Random(seed)  # ruff: ignore[suspicious-non-cryptographic-random-usage] - a reproducible sample, not security
    ranked = sorted(
        rows,
        key=lambda row: (-LEVELS.index(row.hardness), -len(row.query), rng.random()),
    )
    taken: Counter[str] = Counter()
    picked: list[BirdRow] = []
    for row in ranked:
        if len(picked) == count:
            break
        if taken[row.db_id] < cap:
            taken[row.db_id] += 1
            picked.append(row)
    rng.shuffle(picked)
    return picked


def load_bird(
    train: Path, databases: Path, dev_dbs: set[str]
) -> tuple[list[BirdRow], Counter[str]]:
    """Read the filtered train file, keep rows whose gold SQL runs in time with rows.

    Rows of a dev database are dropped first. The counter holds the drops by reason.
    """
    items = read_jsonl(train)
    dropped: Counter[str] = Counter()
    rows: list[BirdRow] = []
    for index, item in enumerate(items):
        if item["db_id"] in dev_dbs:
            dropped["dev_database"] += 1
        else:
            rows.append(
                BirdRow(
                    index,
                    item["db_id"],
                    item["question"],
                    item["evidence"],
                    item["SQL"],
                    bird_hardness(item["SQL"]),
                )
            )
    runnable, reasons = execution_filter(
        [Example(r.index, r.db_id, r.question, r.query, r.hardness) for r in rows],
        databases,
        locate=lambda root, db_id: root / db_id / f"{db_id}.sqlite",
    )
    dropped.update(reasons)
    keep = {example.id for example in runnable}
    return [row for row in rows if row.index in keep], dropped
