"""Tests for the execution-based majority vote in execacc."""

import sqlite3
from typing import TYPE_CHECKING

import pytest

from sqlpilot.execacc import choose

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def db(tmp_path: Path) -> Path:
    path = tmp_path / "db.sqlite"
    connection = sqlite3.connect(path)
    _ = connection.execute("CREATE TABLE t (a INTEGER)")
    _ = connection.executemany("INSERT INTO t VALUES (?)", [(1,), (2,)])
    connection.commit()
    connection.close()
    return path


ONE = "SELECT a FROM t WHERE a = 1"
TWO = "SELECT a FROM t WHERE a = 2"
BROKEN = "SELECT nope FROM t"


@pytest.mark.parametrize(
    ("candidates", "expected"),
    [
        ([ONE, TWO, TWO], 1),
        ([ONE, TWO, ONE, TWO], 0),
        ([TWO, ONE, ONE, TWO], 0),
        ([BROKEN, BROKEN, TWO], 2),
        ([BROKEN, "", ONE], 2),
        ([BROKEN, "", BROKEN], 0),
        ([ONE, "SELECT a FROM t WHERE a = 1 UNION ALL SELECT 1", TWO], 0),
        (["SELECT a FROM t WHERE a = 1 UNION ALL SELECT 1", TWO, ONE], 0),
    ],
)
def test_the_largest_group_of_equal_row_sets_wins(
    db: Path, candidates: list[str], expected: int
) -> None:
    assert choose(db, candidates) == expected


def test_a_candidate_that_errors_never_beats_one_that_runs(db: Path) -> None:
    assert choose(db, [BROKEN, BROKEN, BROKEN, ONE]) == 3


def test_a_timeout_counts_as_a_failure(db: Path) -> None:
    slow = (
        "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) "
        "SELECT count(*) FROM c"
    )
    assert choose(db, [slow, slow, ONE], timeout=0.2) == 2


def test_a_single_candidate_is_kept_without_running_it(db: Path) -> None:
    assert choose(db, [BROKEN]) == 0
    assert choose(db, []) == 0
