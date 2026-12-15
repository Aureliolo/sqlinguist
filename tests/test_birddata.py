"""BIRD selection, the translation job for it and its join back."""

import json
import sqlite3
from typing import TYPE_CHECKING

from sqlpilot.birddata import BirdRow, bird_hardness, select_hard
from sqlpilot.data_cli import main
from sqlpilot.spiderdata import read_jsonl

if TYPE_CHECKING:
    from pathlib import Path

    import pytest

EASY = "SELECT name FROM shop"
HARD = (
    "SELECT a, COUNT(b) FROM shop AS s JOIN item AS i ON s.id = i.id "
    "WHERE x = 'F' GROUP BY a HAVING COUNT(b) > 2 ORDER BY a LIMIT 3"
)
NESTED = "SELECT name FROM shop WHERE id IN (SELECT id FROM item WHERE price > 5)"


def _row(index: int, db_id: str, query: str, evidence: str = "") -> BirdRow:
    return BirdRow(
        index, db_id, f"Question {index}?", evidence, query, bird_hardness(query)
    )


def test_the_sql_is_ranked_easy_below_nested_and_joined() -> None:
    levels = ("easy", "medium", "hard", "extra")
    assert bird_hardness(EASY) == "easy"
    assert levels.index(bird_hardness(HARD)) > levels.index(bird_hardness(EASY))
    assert levels.index(bird_hardness(NESTED)) > levels.index(bird_hardness(EASY))


def test_the_hardest_rows_win_and_one_database_is_capped() -> None:
    rows = [_row(i, "a", HARD) for i in range(5)] + [
        _row(9, "b", EASY),
        _row(10, "c", HARD),
    ]
    picked = select_hard(rows, 4, 2, 0)
    assert sum(row.db_id == "a" for row in picked) == 2
    assert {row.db_id for row in picked} == {"a", "c", "b"}
    assert [r.index for r in select_hard(rows, 4, 2, 0)] == [r.index for r in picked]


def test_a_harder_then_longer_row_beats_the_rest_and_the_order_is_shuffled() -> None:
    rows = [_row(i, f"d{i}", HARD + " " * i) for i in range(4)]
    rows += [_row(i, f"d{i}", EASY + " " * i) for i in range(4, 8)]
    picks = [[r.index for r in select_hard(rows, 2, 2, seed)] for seed in range(20)]
    assert all(sorted(p) == [2, 3] for p in picks)
    assert len({tuple(p) for p in picks}) == 2


def _bird(tmp_path: Path) -> tuple[Path, Path, Path]:
    databases = tmp_path / "dbs"
    for db_id in ("train_db", "dev_db"):
        (databases / db_id).mkdir(parents=True)
        with sqlite3.connect(databases / db_id / f"{db_id}.sqlite") as connection:
            _ = connection.execute("CREATE TABLE shop (name TEXT, gender TEXT)")
            _ = connection.execute("CREATE TABLE empty (name TEXT)")
            _ = connection.execute("INSERT INTO shop VALUES ('Ann', 'F')")
    items = [
        {
            "db_id": "train_db",
            "question": "Who is F?",
            "evidence": "x refers to gender = 'F'",
            "SQL": "SELECT name FROM shop WHERE gender = 'F'",
        },
        {
            "db_id": "train_db",
            "question": "Nobody",
            "evidence": "",
            "SQL": "SELECT name FROM empty",
        },
        {
            "db_id": "train_db",
            "question": "Broken",
            "evidence": "",
            "SQL": "SELECT nope FROM shop",
        },
        {
            "db_id": "dev_db",
            "question": "Dev one",
            "evidence": "",
            "SQL": "SELECT name FROM shop",
        },
    ]
    train = tmp_path / "train.jsonl"
    _ = train.write_text("".join(json.dumps(i) + "\n" for i in items), encoding="utf-8")
    dev = tmp_path / "dev.json"
    _ = dev.write_text(json.dumps([{"db_id": "dev_db"}]), encoding="utf-8")
    return train, databases, dev


def test_selection_keeps_runnable_rows_and_drops_dev_databases(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    train, databases, dev = _bird(tmp_path)
    out = tmp_path / "picked.jsonl"
    main([
        "bird-select",
        "--train",
        str(train),
        "--databases",
        str(databases),
        "--dev",
        str(dev),
        "--out",
        str(out),
    ])
    report = json.loads(capsys.readouterr().out)
    assert [row["index"] for row in read_jsonl(out)] == [0]
    assert report["dropped"] == {"dev_database": 1, "no_rows": 1, "error": 1}


def test_a_hint_literal_the_question_holds_is_masked(tmp_path: Path) -> None:
    rows = [
        BirdRow(
            3,
            "d",
            "Which shop sells Café Noir?",
            "coffee refers to brand = 'Café Noir'",
            "SELECT name FROM shop",
            "easy",
        )
    ]
    picked, job = tmp_path / "p.jsonl", tmp_path / "j.jsonl"
    _ = picked.write_text(json.dumps(rows[0].__dict__) + "\n", encoding="utf-8")
    main(["bird-job", "--rows", str(picked), "--out", str(job), "--languages", "de"])
    assert read_jsonl(job) == [{"row_id": "q3", "prompt": "Which shop sells [V1]?"}]
    assert "coffee" not in job.read_text(encoding="utf-8")


def test_the_join_keeps_the_english_hint_and_the_gold_sql(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    picked = tmp_path / "picked.jsonl"
    rows = [
        BirdRow(
            0,
            "train_db",
            "Which shop sells Café Noir?",
            "coffee refers to brand = 'Café Noir'",
            "SELECT name FROM shop",
            "easy",
        )
    ]
    _ = picked.write_text(json.dumps(rows[0].__dict__) + "\n", encoding="utf-8")
    sent = "Which shop sells [V1]?"
    translated, out = tmp_path / "t.jsonl", tmp_path / "out.jsonl"
    lines = [
        {
            "original_completion": "q0",
            "target_language_code": "original",
            "original_prompt": sent,
        },
        {
            "original_completion": "q0",
            "target_language_code": "de",
            "original_prompt": "Welcher Laden verkauft [V1]?",
        },
    ]
    _ = translated.write_text(
        "".join(json.dumps(r) + "\n" for r in lines), encoding="utf-8"
    )
    main([
        "bird-join",
        "--rows",
        str(picked),
        "--translated",
        str(translated),
        "--out",
        str(out),
        "--languages",
        "de",
    ])
    assert read_jsonl(out) == [
        {
            "db_id": "train_db",
            "question": "Welcher Laden verkauft Café Noir?",
            "evidence": "coffee refers to brand = 'Café Noir'",
            "SQL": "SELECT name FROM shop",
            "language": "de",
            "source_index": 0,
            "question_en": "Which shop sells Café Noir?",
        }
    ]
    assert "de 1 0 {}" in capsys.readouterr().out


def test_a_row_whose_hint_literal_is_lost_is_dropped(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    picked = tmp_path / "picked.jsonl"
    row = BirdRow(
        0,
        "d",
        "Which shop sells Café Noir?",
        "coffee refers to brand = 'Café Noir'",
        "SELECT name FROM shop",
        "easy",
    )
    _ = picked.write_text(json.dumps(row.__dict__) + "\n", encoding="utf-8")
    translated, out = tmp_path / "t.jsonl", tmp_path / "out.jsonl"
    lines = [
        {
            "original_completion": "q0",
            "target_language_code": "original",
            "original_prompt": "Which shop sells [V1]?",
        },
        {
            "original_completion": "q0",
            "target_language_code": "de",
            "original_prompt": "Welcher Laden verkauft Schwarzcafé?",
        },
    ]
    _ = translated.write_text(
        "".join(json.dumps(r) + "\n" for r in lines), encoding="utf-8"
    )
    main([
        "bird-join",
        "--rows",
        str(picked),
        "--translated",
        str(translated),
        "--out",
        str(out),
        "--languages",
        "de",
    ])
    assert read_jsonl(out) == []
    assert "placeholder_lost" in capsys.readouterr().out
