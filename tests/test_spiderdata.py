"""Spider train loading, execution filter, overlap check, hardness and selection."""

import json
import sqlite3
from collections import Counter
from typing import TYPE_CHECKING, Any

import pytest

from sqlpilot.data_cli import main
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
    write_jsonl,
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


def test_a_result_of_only_nulls_is_dropped(tmp_path: Path) -> None:
    root = tmp_path / "spider"
    (root / "database" / "shop").mkdir(parents=True)
    connection = sqlite3.connect(root / "database" / "shop" / "shop.sqlite")
    _ = connection.execute("CREATE TABLE item (price INTEGER)")
    connection.commit()
    connection.close()
    rows = [Example(0, "shop", "q", "SELECT avg(price) FROM item", "easy")]
    kept, dropped = execution_filter(rows, root)
    assert not kept
    assert dropped == {"null_only": 1}


def test_jsonl_files_use_unix_line_endings(tmp_path: Path) -> None:
    write_jsonl(tmp_path / "x.jsonl", [{"a": 1}, {"a": 2}])
    assert (tmp_path / "x.jsonl").read_bytes() == b'{"a": 1}\n{"a": 2}\n'


def test_the_filter_command_reports_the_test_sets_it_checked(
    spider: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    other = tmp_path / "dev.json"
    _ = other.write_text(json.dumps([{"db_id": "x"}]), encoding="utf-8")
    out = tmp_path / "kept.jsonl"
    main([
        "filter",
        "--spider",
        str(spider),
        "--out",
        str(out),
        "--test-set",
        f"dev={other}",
        "--timeout",
        "0.3",
    ])
    report = json.loads(capsys.readouterr().out)
    assert report["checked_test_sets"] == ["dev"]
    assert report["kept"] == 1
    assert [row.question for row in read_examples(out)] == ["q0"]


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ([], "--test-set"),
        (["--test-set", "dev.json"], "'dev.json' is not NAME=PATH"),
        (
            ["--test-set", "dev=a.json", "--test-set", "dev=b.json"],
            "--test-set name given twice: dev",
        ),
    ],
)
def test_the_filter_command_needs_one_named_path_per_test_set(
    spider: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    arguments: list[str],
    message: str,
) -> None:
    with pytest.raises(SystemExit) as stopped:
        main([
            "filter",
            "--spider",
            str(spider),
            "--out",
            str(tmp_path / "o"),
            *arguments,
        ])
    assert stopped.value.code == 2
    assert message in capsys.readouterr().err
