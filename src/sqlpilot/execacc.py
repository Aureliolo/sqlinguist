"""Execution accuracy on one Spider SQLite database, as test-suite-sql-eval compares.

Usage: execution_match(db_path, predicted_sql, gold_sql), or bird_match for BIRD.
choose(db_path, candidates) picks one of several candidates by majority vote.
"""

import re
import sqlite3
import time
from collections import Counter
from itertools import product
from typing import TYPE_CHECKING, Protocol, cast

import sqlparse
from sqlparse.exceptions import SQLParseError

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

Row = tuple[object, ...]
TIMEOUT_SECONDS = 30.0
PROGRESS_STEPS = 10_000


class Token(Protocol):
    value: str
    ttype: object
    is_whitespace: bool


def _decode(raw: bytes) -> str:
    return raw.decode(errors="ignore")


def _normalise(sql: str) -> str:
    # The official evaluation repairs split operators and drops DISTINCT first.
    sql = sql.replace("> =", ">=").replace("< =", "<=").replace("! =", "!=")
    tokens: Iterator[Token] = cast(  # sqlparse is untyped
        "Iterator[Token]", sqlparse.parse(sql)[0].flatten()
    )
    sql = "".join(token.value for token in tokens if token.value.lower() != "distinct")
    return re.sub(
        r"YEAR\s*\(\s*CURDATE\s*\(\s*\)\s*\)\s*", "2020", sql, flags=re.IGNORECASE
    )


def open_readonly(db_path: Path) -> sqlite3.Connection:
    # immutable: a read-only mount cannot hold the -shm file a WAL database needs.
    return sqlite3.connect(
        f"{db_path.resolve().as_uri()}?mode=ro&immutable=1", uri=True
    )


def run_query(db_path: Path, sql: str, timeout: float) -> list[Row] | None:
    # Read-only, so a predicted DELETE or DROP cannot damage the shared database.
    connection = open_readonly(db_path)
    connection.text_factory = _decode
    deadline = time.monotonic() + timeout
    connection.set_progress_handler(lambda: time.monotonic() > deadline, PROGRESS_STEPS)
    try:
        rows = cast("list[Row]", connection.execute(sql).fetchall())
    except sqlite3.Error:
        return None
    else:
        return rows
    finally:
        connection.close()


def _unordered(row: Row) -> Row:
    return tuple(sorted(row, key=lambda value: str(value) + str(type(value))))


def _same_rows(first: list[Row], second: list[Row], *, order_matters: bool) -> bool:
    if order_matters:
        return first == second
    return Counter(first) == Counter(second)


def _same_result(gold: list[Row], predicted: list[Row], *, order_matters: bool) -> bool:
    if not gold and not predicted:
        return True
    if len(gold) != len(predicted) or len(gold[0]) != len(predicted[0]):
        return False
    if not _same_rows(
        [_unordered(row) for row in gold],
        [_unordered(row) for row in predicted],
        order_matters=order_matters,
    ):
        return False
    # Columns may come in any order, so try every column permutation that can match.
    width = len(gold[0])
    gold_values = [{row[i] for row in gold} for i in range(width)]
    predicted_values = [{row[i] for row in predicted} for i in range(width)]
    candidates = [
        [j for j in range(width) if predicted_values[j] <= gold_values[i]]
        for i in range(width)
    ]
    return any(
        _same_rows(
            gold,
            [tuple(row[j] for j in perm) for row in predicted],
            order_matters=order_matters,
        )
        for perm in product(*candidates)
        if len(set(perm)) == width
    )


def bird_match(
    db_path: Path, predicted: str, gold: str, timeout: float = TIMEOUT_SECONDS
) -> bool:
    """BIRD's rule: both queries run and return the same set of rows.

    Neither row order nor duplicate rows count. A gold query that fails or times out
    scores the question as wrong, as BIRD's own evaluator does.
    """
    gold_rows = run_query(db_path, gold, timeout)
    if gold_rows is None or not predicted.strip():
        return False
    predicted_rows = run_query(db_path, predicted, timeout)
    return predicted_rows is not None and set(predicted_rows) == set(gold_rows)


def execution_match(
    db_path: Path, predicted: str, gold: str, timeout: float = TIMEOUT_SECONDS
) -> bool:
    """Say whether both queries run and return the same rows.

    Row order counts only when the gold query has ORDER BY. A prediction that fails or
    exceeds the timeout is wrong. A gold query that fails raises ValueError.
    """
    gold_sql = _normalise(gold)
    gold_rows = run_query(db_path, gold_sql, timeout)
    if gold_rows is None:
        msg = f"gold query failed: {gold}"
        raise ValueError(msg)
    if not predicted.strip():
        return False
    # sqlparse refuses over-long input, which only a degenerate prediction produces.
    try:
        predicted_sql = _normalise(predicted)
    except SQLParseError:
        return False
    predicted_rows = run_query(db_path, predicted_sql, timeout)
    if predicted_rows is None:
        return False
    return _same_result(
        gold_rows, predicted_rows, order_matters="order by" in gold_sql.lower()
    )


def choose(
    db_path: Path, candidates: list[str], timeout: float = TIMEOUT_SECONDS
) -> int:
    """Pick the first member of the largest group of candidates with one row set.

    Rows compare as BIRD's scorer compares them: as a set. A candidate that is empty,
    errors or times out joins no group. Ties go to the group seen first, and when every
    candidate fails the first one is kept.
    """
    if len(candidates) < 2:  # ruff: ignore[magic-value-comparison] - one candidate needs no execution
        return 0
    groups: dict[frozenset[tuple[object, ...]], list[int]] = {}
    for index, sql in enumerate(candidates):
        rows = run_query(db_path, sql, timeout) if sql.strip() else None
        if rows is not None:
            groups.setdefault(frozenset(rows), []).append(index)
    if not groups:
        return 0
    return min(groups.values(), key=lambda members: (-len(members), members[0]))[0]
