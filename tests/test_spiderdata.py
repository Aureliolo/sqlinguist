"""Spider train loading, execution filter, overlap check, hardness and selection."""

import json
import sqlite3
from collections import Counter
from typing import TYPE_CHECKING, Any

import pytest

from sqlpilot.hardness import hardness
from sqlpilot.spiderdata import (
    Example,
    check_overlap,
    db_ids_of,
    execution_filter,
    load_train,
    read_examples,
    select,
    write_examples,
)

if TYPE_CHECKING:
    from pathlib import Path

LOOP = (
    "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) "
    "SELECT count(*) FROM c"
)


def _parsed(**changes: Any) -> dict[str, Any]:  # ruff: ignore[any-type] - clause values vary
    base: dict[str, Any] = {
        "from": {"table_units": [["table_unit", 0]], "conds": []},
        "select": [False, [[0, [0, [0, 0, False], None]]]],
        "where": [],
        "groupBy": [],
        "having": [],
        "orderBy": [],
        "limit": None,
        "intersect": None,
        "union": None,
        "except": None,
    }
    return base | changes


def _cond(value: object = 1.0) -> list[object]:
    return [False, 2, [0, [0, 1, False], None], value, None]


def test_a_plain_select_is_easy() -> None:
    assert hardness(_parsed()) == "easy"


def test_two_conditions_make_a_query_medium() -> None:
    assert hardness(_parsed(where=[_cond(), "and", _cond()])) == "medium"


def test_one_subquery_makes_a_query_hard() -> None:
    assert hardness(_parsed(where=[_cond(_parsed())])) == "hard"


def test_two_nested_parts_make_a_query_extra() -> None:
    assert hardness(_parsed(where=[_cond(_parsed())], union=_parsed())) == "extra"


@pytest.fixture
def spider(tmp_path: Path) -> Path:
    root = tmp_path / "spider"
    items = [
        {
            "db_id": "shop",
            "question": "q0",
            "query": "SELECT name FROM item",
            "sql": _parsed(),
        },
        {
            "db_id": "shop",
            "question": "q1",
            "query": "SELECT name FROM nope",
            "sql": _parsed(),
        },
        {
            "db_id": "shop",
            "question": "q2",
            "query": "SELECT name FROM item WHERE price > 100",
            "sql": _parsed(),
        },
        {"db_id": "shop", "question": "q3", "query": LOOP, "sql": _parsed()},
    ]
    (root / "database" / "shop").mkdir(parents=True)
    _ = (root / "train_spider.json").write_text(json.dumps(items), encoding="utf-8")
    _ = (root / "train_others.json").write_text(
        json.dumps([{**items[0], "question": "other"}]), encoding="utf-8"
    )
    connection = sqlite3.connect(root / "database" / "shop" / "shop.sqlite")
    _ = connection.execute("CREATE TABLE item (name TEXT, price INTEGER)")
    _ = connection.execute("INSERT INTO item VALUES ('pen', 5)")
    connection.commit()
    connection.close()
    return root


def test_only_train_spider_is_loaded(spider: Path) -> None:
    rows = load_train(spider)
    assert [row.question for row in rows] == ["q0", "q1", "q2", "q3"]
    assert rows[0] == Example(0, "shop", "q0", "SELECT name FROM item", "easy")


def test_rows_are_dropped_by_reason_and_the_rest_kept(spider: Path) -> None:
    kept, dropped = execution_filter(load_train(spider), spider, timeout=0.3)
    assert [row.question for row in kept] == ["q0"]
    assert dropped == Counter({"error": 1, "no_rows": 1, "timeout": 1})


def test_a_shared_database_fails_the_overlap_check(
    spider: Path, tmp_path: Path
) -> None:
    rows = load_train(spider)
    test_file = tmp_path / "dev.json"
    _ = test_file.write_text(
        json.dumps([{"db_id": "shop"}, {"db_id": "x"}]), encoding="utf-8"
    )
    assert db_ids_of(test_file) == {"shop", "x"}
    with pytest.raises(ValueError, match=r"dev.*shop"):
        check_overlap(rows, {"dev": db_ids_of(test_file), "other": {"y"}})
    check_overlap(rows, {"other": {"y"}})


def _many() -> list[Example]:
    return [
        Example(i, f"db{i % 5}", "q", "SELECT 1", ("easy", "hard")[i % 2])
        for i in range(200)
    ]


def test_selection_has_the_exact_count_and_is_repeatable() -> None:
    first = select(_many(), 33, seed=1)
    assert len(first) == 33
    assert first == select(_many(), 33, seed=1)
    assert first != select(_many(), 33, seed=2)


def test_selection_covers_every_database_and_hardness_in_proportion() -> None:
    picked = select(_many(), 40, seed=0)
    assert Counter((row.db_id, row.hardness) for row in picked) == Counter({
        (f"db{d}", h): 4 for d in range(5) for h in ("easy", "hard")
    })


def test_asking_for_more_than_exists_returns_everything() -> None:
    assert len(select(_many(), 999, seed=0)) == 200


def test_examples_survive_a_file_round_trip(tmp_path: Path) -> None:
    rows = _many()[:3]
    write_examples(tmp_path / "rows.jsonl", rows)
    assert read_examples(tmp_path / "rows.jsonl") == rows
