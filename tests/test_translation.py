"""Translation job file, join back checks and training export."""

import json
import sqlite3
from typing import TYPE_CHECKING

import pytest

from sqlpilot.data_cli import main
from sqlpilot.pilot import SYSTEM_PROMPT
from sqlpilot.spiderdata import Example, read_jsonl, write_examples
from sqlpilot.translation import export_train, join_translations, write_job

if TYPE_CHECKING:
    from pathlib import Path

LANGUAGES = ("de", "fr")
DUTCH = Example(
    7,
    "shop",
    "List items made in Dutch with price above 5.",
    ("SELECT item_name FROM item WHERE country = 'Dutch' AND price > 5"),
    "medium",
)
CODE = Example(
    8, "shop", "Show the item_name of every item.", "SELECT item_name FROM item", "easy"
)


def _row(row_id: str, language: str, prompt: str) -> dict[str, str]:
    return {"row_id": row_id, "language": language, "prompt": prompt}


def test_the_job_has_only_a_join_id_and_the_question(tmp_path: Path) -> None:
    write_job([DUTCH], tmp_path / "job.jsonl", LANGUAGES)
    assert read_jsonl(tmp_path / "job.jsonl") == [
        {"row_id": "q7", "prompt": DUTCH.question}
    ]
    params = json.loads((tmp_path / "job.params.json").read_text(encoding="utf-8"))
    assert params == {"sample_rate": 1.0, "languages": ["de", "fr"]}


def test_a_faithful_translation_joins_to_its_gold_sql() -> None:
    kept, dropped = join_translations(
        [DUTCH],
        [_row("q7", "de", "Zeige Artikel aus Dutch mit Preis über 5.")],
        LANGUAGES,
    )
    assert not dropped
    assert (kept[0].db_id, kept[0].query, kept[0].language) == (
        "shop",
        DUTCH.query,
        "de",
    )


@pytest.mark.parametrize(
    ("row", "reason"),
    [
        (
            _row("q7", "de", "Zeige Artikel aus Holland mit Preis über 5."),
            "literal_changed",
        ),
        (
            _row("q7", "de", "Zeige Artikel aus Dutch mit Preis über fünf."),
            "literal_changed",
        ),
        (_row("q99", "de", "Dutch 5"), "unknown_row"),
        (_row("q7", "xx", "Dutch 5"), "unknown_language"),
    ],
)
def test_a_row_that_fails_a_check_is_dropped_and_counted(
    row: dict[str, str], reason: str
) -> None:
    kept, dropped = join_translations([DUTCH], [row], LANGUAGES)
    assert not kept
    assert dropped == {reason: 1}


def test_a_literal_the_english_question_lacks_is_not_required() -> None:
    english = Example(
        1, "shop", "Items sold in Spain.", "SELECT * FROM item LIMIT 3", "easy"
    )
    kept, _ = join_translations(
        [english], [_row("q1", "fr", "Articles vendus en Espagne.")], LANGUAGES
    )
    assert len(kept) == 1


def test_a_repeated_row_is_dropped() -> None:
    same = _row("q7", "de", "Dutch 5")
    kept, dropped = join_translations([DUTCH], [same, same], LANGUAGES)
    assert len(kept) == 1
    assert dropped == {"duplicate": 1}


def test_a_translated_identifier_is_dropped() -> None:
    kept, dropped = join_translations(
        [CODE],
        [_row("q8", "fr", "Montre le nom_article de chaque article.")],
        LANGUAGES,
    )
    assert not kept
    assert dropped == {"identifier_translated": 1}
    kept, _ = join_translations(
        [CODE], [_row("q8", "fr", "Montre le item_name de chaque article.")], LANGUAGES
    )
    assert len(kept) == 1


def _spider(tmp_path: Path) -> Path:
    root = tmp_path / "spider"
    (root / "database" / "shop").mkdir(parents=True)
    connection = sqlite3.connect(root / "database" / "shop" / "shop.sqlite")
    _ = connection.execute(
        "CREATE TABLE item (item_name TEXT, country TEXT, price INT)"
    )
    _ = connection.execute("INSERT INTO item VALUES ('pen', 'Dutch', 6)")
    connection.commit()
    connection.close()
    return root


def test_export_writes_english_and_translated_chat_rows_and_audit_samples(
    tmp_path: Path,
) -> None:
    spider = _spider(tmp_path)
    translated = [_row("q7", "de", "Zeige Artikel aus Dutch mit Preis über 5.")]
    joined, _ = join_translations([DUTCH], translated, LANGUAGES)
    export_train([DUTCH], joined, spider, tmp_path / "out")
    rows = read_jsonl(tmp_path / "out" / "train.jsonl")
    assert [row["language"] for row in rows] == ["en", "de"]
    system, user, assistant = rows[1]["messages"]
    assert system["content"] == SYSTEM_PROMPT
    assert "CREATE TABLE item" in user["content"]
    assert user["content"].endswith(
        "Question: Zeige Artikel aus Dutch mit Preis über 5."
    )
    assert assistant["content"] == f"```sql\n{DUTCH.query}\n```"
    audit = read_jsonl(tmp_path / "out" / "audit-de.jsonl")
    assert audit[0]["question_en"] == DUTCH.question
    assert audit[0]["query"] == DUTCH.query


def test_the_audit_sample_holds_at_most_100_rows_per_language(tmp_path: Path) -> None:
    spider = _spider(tmp_path)
    rows = [Example(i, "shop", f"Dutch {i}", "SELECT 1", "easy") for i in range(150)]
    translated = [_row(f"q{i}", "fr", f"Néerlandais {i}") for i in range(150)]
    joined, _ = join_translations(rows, translated, LANGUAGES)
    export_train(rows, joined, spider, tmp_path / "out")
    assert len(read_jsonl(tmp_path / "out" / "audit-fr.jsonl")) == 100


@pytest.mark.parametrize(
    "prompt",
    [
        "",
        "  ",
        "zzz"[:0] + "  list ITEMS made in dutch with price above 5. ",
        DUTCH.question,
    ],
)
def test_an_empty_or_unchanged_prompt_is_dropped(prompt: str) -> None:
    plain = Example(
        9, "shop", "List items made in Dutch with price above 5.", "SELECT 1", "easy"
    )
    joined, dropped = join_translations([plain], [_row("q9", "de", prompt)], LANGUAGES)
    assert joined == []
    assert dropped["untranslated"] == 1


def test_the_cli_runs_select_job_join_and_export(tmp_path: Path) -> None:
    spider = _spider(tmp_path)
    rows = tmp_path / "rows.jsonl"
    write_examples(rows, [DUTCH])
    picked, job = tmp_path / "picked.jsonl", tmp_path / "job.jsonl"
    main(["select", "--rows", str(rows), "--out", str(picked), "--count", "1"])
    main(["job", "--rows", str(picked), "--out", str(job), "--languages", "de"])
    translated, joined = tmp_path / "translated.jsonl", tmp_path / "joined.jsonl"
    _ = translated.write_text(
        json.dumps(_row("q7", "de", "Dutch 5")) + "\n", encoding="utf-8"
    )
    main([
        "join",
        "--rows",
        str(picked),
        "--translated",
        str(translated),
        "--languages",
        "de",
        "--out",
        str(joined),
    ])
    main([
        "export",
        "--spider",
        str(spider),
        "--rows",
        str(picked),
        "--joined",
        str(joined),
        "--out-dir",
        str(tmp_path / "out"),
    ])
    assert len(read_jsonl(tmp_path / "out" / "train.jsonl")) == 2
