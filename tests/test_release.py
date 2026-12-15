"""The Hugging Face release folder: rows, flags, card counts, database disjointness."""

import json
from typing import TYPE_CHECKING

import pytest

from sqlpilot.data_cli import main
from sqlpilot.spiderdata import Example, read_jsonl, write_examples, write_jsonl

if TYPE_CHECKING:
    from pathlib import Path


def _dev(question: str, db_id: str = "dev_db") -> dict[str, object]:
    return {"db_id": db_id, "query": "SELECT 1", "question": question}


def _inputs(
    tmp_path: Path, train_db: str = "train_db", joined_db: str = "train_db"
) -> list[str]:
    rows, joined = tmp_path / "rows.jsonl", tmp_path / "joined.jsonl"
    write_examples(rows, [Example(3, train_db, "How many?", "SELECT 1", "easy")])
    write_jsonl(
        joined,
        [
            {
                "id": 3,
                "db_id": joined_db,
                "language": "de",
                "question_en": "How many?",
                "question": "Wie viele?",
                "query": "SELECT 1",
                "hardness": "easy",
            }
        ],
    )
    english, italian = tmp_path / "en.json", tmp_path / "it.json"
    _ = english.write_text(json.dumps([_dev("A?"), _dev("B?")]), encoding="utf-8")
    _ = italian.write_text(json.dumps([_dev("Uno?"), _dev("B?")]), encoding="utf-8")
    return [
        "release",
        "--rows", str(rows),
        "--joined", str(joined),
        "--dev-en", str(english),
        "--dev-extra", f"it={italian}",
        "--out", str(tmp_path / "out"),
    ]  # fmt: skip


def _bytes(folder: Path) -> dict[str, bytes]:
    return {str(p): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


def test_release_writes_train_rows_for_english_and_translations(tmp_path: Path) -> None:
    main(_inputs(tmp_path))
    rows = read_jsonl(tmp_path / "out/data/train.jsonl")
    assert [(row["language"], row["question"]) for row in rows] == [
        ("en", "How many?"),
        ("de", "Wie viele?"),
    ]
    assert sorted(rows[1]) == [
        "db_id",
        "english_fallback",
        "id",
        "language",
        "query",
        "question",
        "question_en",
    ]


def test_dev_rows_that_kept_the_english_question_are_flagged(tmp_path: Path) -> None:
    main(_inputs(tmp_path))
    rows = read_jsonl(tmp_path / "out/data/dev_it.jsonl")
    assert [row["english_fallback"] for row in rows] == [False, True]
    assert rows[0]["question_en"] == "A?"


def test_the_output_is_the_same_bytes_on_a_second_run(tmp_path: Path) -> None:
    args = _inputs(tmp_path)
    main(args)
    first = _bytes(tmp_path / "out")
    main(args)
    assert first == _bytes(tmp_path / "out")
    assert len(first) == 3


def test_the_card_has_front_matter_and_counts_from_the_files(tmp_path: Path) -> None:
    main(_inputs(tmp_path))
    card = (tmp_path / "out/README.md").read_text(encoding="utf-8")
    assert card.startswith("---\nlicense: cc-by-sa-4.0\n")
    for line in (
        "- table-question-answering",
        "- text-generation",
        "- n<1K",
        "    path: data/dev_it.jsonl",
        "- it",
        "- de",
    ):
        assert line in card
    assert "| Italian (it) | 2 | 1 |" in card
    assert "| German (de) | 1 | 0 |" in card
    assert "machine-translated" in card
    assert "It is not checked by people." in card
    assert "not included" in card
    assert "@inproceedings{yu-etal-2018-spider" in card


def test_a_bad_dev_language_code_stops_the_release_before_any_write(
    tmp_path: Path,
) -> None:
    for code in ("pt-BR", "en"):
        args = _inputs(tmp_path)
        place = args.index("--dev-extra") + 1
        args[place] = args[place].replace("it=", f"{code}=")
        with pytest.raises(ValueError, match="unknown dev language"):
            main(args)
        assert not (tmp_path / "out").exists()


def test_a_stale_dev_file_from_an_earlier_run_is_removed(tmp_path: Path) -> None:
    stale = tmp_path / "out/data/dev_fr.jsonl"
    stale.parent.mkdir(parents=True)
    _ = stale.write_text("{}\n", encoding="utf-8")
    main(_inputs(tmp_path))
    assert not stale.exists()


def test_unrelated_files_in_the_data_folder_survive(tmp_path: Path) -> None:
    keep = tmp_path / "out/data/keep-me.txt"
    keep.parent.mkdir(parents=True)
    _ = keep.write_text("x", encoding="utf-8")
    main(_inputs(tmp_path))
    assert keep.exists()


def test_the_card_names_languages_and_counts_them_from_the_data(tmp_path: Path) -> None:
    main(_inputs(tmp_path))
    card = (tmp_path / "out/README.md").read_text(encoding="utf-8")
    assert "English and 1 other languages" in card
    assert "## Test set Italian" in card
    assert "No public Spider-style set exists for this language" in card
    for line in (
        "pretty_name:",
        "- text-to-sql",
        "multilinguality:",
        "source_datasets:",
    ):
        assert line in card
    assert "checked by execution" not in card
    assert "- adaption" not in card
    assert "- autoscientist" not in card


def test_a_dev_database_in_the_train_rows_stops_the_release(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="share databases"):
        main(_inputs(tmp_path, train_db="dev_db"))


def test_a_dev_database_in_a_joined_row_stops_the_release(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="share databases"):
        main(_inputs(tmp_path, joined_db="dev_db"))


def test_no_dev_database_is_in_the_written_train_split(tmp_path: Path) -> None:
    main(_inputs(tmp_path))
    train = {row["db_id"] for row in read_jsonl(tmp_path / "out/data/train.jsonl")}
    dev = {row["db_id"] for row in read_jsonl(tmp_path / "out/data/dev_it.jsonl")}
    assert train.isdisjoint(dev)
