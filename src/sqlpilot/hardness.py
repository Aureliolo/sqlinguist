"""Spider's easy, medium, hard and extra labels, ported from its evaluation script.

Usage: hardness(parsed) takes the `sql` object of a Spider train or dev item.
"""

from typing import Any

type Parsed = dict[str, Any]

LIKE = 9  # index of "like" in Spider's WHERE_OPS
MAX_EASY_PARTS = 1
MAX_MEDIUM_PARTS = 2
MAX_HARD_PARTS = 3


def _cond_units(parsed: Parsed) -> list[Any]:
    return [
        *parsed["from"]["conds"][::2],
        *parsed["where"][::2],
        *parsed["having"][::2],
    ]


def _count_agg(units: list[Any]) -> int:
    return sum(unit[0] != 0 for unit in units)


def _joins_and_clauses(parsed: Parsed) -> int:
    connectives = [
        *parsed["from"]["conds"][1::2],
        *parsed["where"][1::2],
        *parsed["having"][1::2],
    ]
    return int(
        bool(parsed["where"])
        + bool(parsed["groupBy"])
        + bool(parsed["orderBy"])
        + (parsed["limit"] is not None)
        + max(len(parsed["from"]["table_units"]) - 1, 0)
        + connectives.count("or")
        + sum(unit[1] == LIKE for unit in _cond_units(parsed))
    )


def _nested(parsed: Parsed) -> int:
    units = _cond_units(parsed)
    subqueries = sum(
        isinstance(unit[position], dict) for unit in units for position in (3, 4)
    )
    return subqueries + sum(
        parsed[key] is not None for key in ("intersect", "except", "union")
    )


def _others(parsed: Parsed) -> int:
    aggregates = (
        _count_agg(parsed["select"][1])
        + _count_agg(parsed["where"][::2])
        + _count_agg(parsed["groupBy"])
        + _count_agg(parsed["having"][::2])
    )
    if parsed["orderBy"]:
        aggregates += _count_agg([unit[1] for unit in parsed["orderBy"][1] if unit[1]])
    return (
        (aggregates > 1)
        + (len(parsed["select"][1]) > 1)
        + (len(parsed["where"]) > 1)
        + (len(parsed["groupBy"]) > 1)
    )


def _is_hard(parts: int, nested: int, others: int) -> bool:
    if nested == 0:
        return (others > MAX_MEDIUM_PARTS and parts <= MAX_MEDIUM_PARTS) or (
            MAX_MEDIUM_PARTS < parts <= MAX_HARD_PARTS and others <= MAX_MEDIUM_PARTS
        )
    return parts <= MAX_EASY_PARTS and others == 0 and nested <= 1


def hardness(parsed: Parsed) -> str:
    parts, nested, others = _joins_and_clauses(parsed), _nested(parsed), _others(parsed)
    if parts <= MAX_EASY_PARTS and others == 0 and nested == 0:
        return "easy"
    if nested == 0 and (
        (others <= MAX_MEDIUM_PARTS and parts <= MAX_EASY_PARTS)
        or (parts <= MAX_MEDIUM_PARTS and others < MAX_MEDIUM_PARTS)
    ):
        return "medium"
    if _is_hard(parts, nested, others):
        return "hard"
    return "extra"
