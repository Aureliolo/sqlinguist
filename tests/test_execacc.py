"""Execution accuracy on tiny SQLite fixtures."""

import sqlite3
from typing import TYPE_CHECKING

import pytest

from sqlpilot.execacc import bird_match, execution_match, run_query
from sqlpilot.pilot import schema_of

if TYPE_CHECKING:
    from pathlib import Path

LOOP = (
    "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) "
    "SELECT count(*) FROM c"
)


@pytest.fixture
def db(tmp_path: Path) -> Path:
    path = tmp_path / "db.sqlite"
    connection = sqlite3.connect(path)
    _ = connection.execute("CREATE TABLE singer (id INTEGER, name TEXT, age INTEGER)")
    _ = connection.executemany(
        "INSERT INTO singer VALUES (?, ?, ?)",
        [(1, "Ann", 30), (2, "Bob", 20), (3, "Cy", 20)],
    )
    connection.commit()
    connection.close()
    return path


def test_same_rows_in_another_order_match_without_order_by(db: Path) -> None:
    assert execution_match(
        db, "SELECT name FROM singer ORDER BY name DESC", "SELECT name FROM singer"
    )


def test_row_order_matters_when_gold_has_order_by(db: Path) -> None:
    gold = "SELECT name FROM singer ORDER BY name"
    assert execution_match(db, gold, gold)
    assert not execution_match(db, "SELECT name FROM singer ORDER BY name DESC", gold)


def test_column_order_is_ignored(db: Path) -> None:
    assert execution_match(
        db, "SELECT age, name FROM singer", "SELECT name, age FROM singer"
    )


def test_different_rows_do_not_match(db: Path) -> None:
    assert not execution_match(
        db, "SELECT name FROM singer WHERE age > 25", "SELECT name FROM singer"
    )


def test_duplicate_counts_matter(db: Path) -> None:
    assert not execution_match(
        db,
        "SELECT 30 UNION ALL SELECT 30 UNION ALL SELECT 20",
        "SELECT age FROM singer",
    )


def test_distinct_is_ignored_like_the_official_evaluation(db: Path) -> None:
    assert execution_match(
        db, "SELECT DISTINCT age FROM singer", "SELECT age FROM singer"
    )


@pytest.mark.parametrize(
    "predicted",
    [
        "SELEC name FROM singer",
        "SELECT name FROM nowhere",
        "",
        "  ",
        "SELECT 1; SELECT 2",
    ],
)
def test_a_prediction_that_does_not_run_is_wrong(db: Path, predicted: str) -> None:
    assert not execution_match(db, predicted, "SELECT name FROM singer")


def test_a_prediction_that_runs_too_long_is_wrong(db: Path) -> None:
    assert not execution_match(db, LOOP, "SELECT count(*) FROM singer", timeout=0.2)


def test_a_prediction_cannot_change_the_database(db: Path) -> None:
    assert not execution_match(db, "DROP TABLE singer", "SELECT name FROM singer")
    assert execution_match(db, "SELECT name FROM singer", "SELECT name FROM singer")


def test_a_prediction_too_long_to_parse_is_wrong(db: Path) -> None:
    long = "SELECT age FROM singer WHERE " + "age = 1 OR " * 3000 + "age = 1"
    assert not execution_match(db, long, "SELECT age FROM singer")


def test_the_official_year_of_curdate_rewrite_is_applied(db: Path) -> None:
    query = "SELECT name FROM singer WHERE YEAR(CURDATE()) = 2020"
    assert execution_match(db, query, query)


def test_a_gold_query_that_fails_is_an_error(db: Path) -> None:
    with pytest.raises(ValueError, match="gold"):
        _ = execution_match(db, "SELECT 1", "SELECT * FROM nowhere")


def test_bird_counts_a_result_as_a_set_of_rows(db: Path) -> None:
    gold = "SELECT age FROM singer"
    assert bird_match(db, "SELECT DISTINCT age FROM singer ORDER BY age DESC", gold)
    assert bird_match(
        db, "SELECT age FROM singer", "SELECT age FROM singer ORDER BY age"
    )
    assert not bird_match(db, "SELECT age FROM singer WHERE age > 20", gold)
    assert not bird_match(db, "SELECT nope FROM singer", gold)
    assert not bird_match(db, " ", gold)


def test_bird_scores_a_gold_query_that_fails_or_times_out_as_wrong(db: Path) -> None:
    assert not bird_match(db, "SELECT 1", "SELECT nope FROM singer")
    slow = (
        "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c)"
        " SELECT count(*) FROM c"
    )
    assert not bird_match(db, slow, slow, timeout=0.2)


def test_wal_database_opens_immutable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "wal.sqlite"
    connection = sqlite3.connect(path)
    _ = connection.execute("PRAGMA journal_mode=WAL")
    _ = connection.execute("CREATE TABLE t (id INTEGER)")
    _ = connection.execute("INSERT INTO t VALUES (7)")
    connection.commit()
    connection.close()
    real_connect = sqlite3.connect
    opened: list[str] = []

    def spy(database: str, *, uri: bool) -> sqlite3.Connection:
        opened.append(database)
        return real_connect(database, uri=uri)

    monkeypatch.setattr(sqlite3, "connect", spy)
    assert run_query(path, "SELECT id FROM t", 5.0) == [(7,)]
    assert "CREATE TABLE t" in schema_of(path)
    assert len(opened) == 2
    assert all("mode=ro&immutable=1" in uri for uri in opened)
    assert not list(tmp_path.glob("wal.sqlite-*"))
