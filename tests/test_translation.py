"""Translation job file, join back checks and training export."""

import json
import sqlite3
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from sqlpilot.data_cli import main
from sqlpilot.pilot import SYSTEM_PROMPT, chat_messages
from sqlpilot.spiderdata import Example, read_jsonl, write_examples
from sqlpilot.translation import (
    _placeholders,  # ruff: ignore[import-private-name]  # pyright: ignore[reportPrivateUsage]
    _row_id,  # ruff: ignore[import-private-name]  # pyright: ignore[reportPrivateUsage]
    export_train,
    write_job,
)
from sqlpilot.translation import join_translations as join_uploaded

if TYPE_CHECKING:
    from collections import Counter
    from collections.abc import Iterable, Mapping

    from sqlpilot.translation import Translated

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
    return {
        "original_completion": row_id,
        "target_language_code": language,
        "original_prompt": prompt,
    }


def join_translations(
    examples: Iterable[Example],
    translated: Iterable[Mapping[str, str | None]],
    languages: tuple[str, ...] = LANGUAGES,
) -> tuple[list[Translated], Counter[tuple[str, str]], Counter[str]]:
    """Join as the service would deliver: each translated row's original row added."""
    examples, rows = list(examples), list(translated)
    sent = {_row_id(e.id): _placeholders(e.question, e.query)[0] for e in examples}
    have = {
        r["original_completion"]
        for r in rows
        if r.get("target_language_code") == "original"
    }
    originals = [
        _row(row_id, "original", prompt)
        for row_id, prompt in sent.items()
        if row_id not in have
        and any(r.get("original_completion") == row_id for r in rows)
    ]
    return join_uploaded(examples, [*rows, *originals], languages)


def test_the_job_has_only_a_join_id_and_the_question(tmp_path: Path) -> None:
    write_job([DUTCH], tmp_path / "job.jsonl", LANGUAGES)
    assert read_jsonl(tmp_path / "job.jsonl") == [
        {"row_id": "q7", "prompt": "List items made in [V1] with price above [V2]."}
    ]
    params = json.loads((tmp_path / "job.params.json").read_text(encoding="utf-8"))
    assert params == {"sample_rate": 1.0, "languages": ["de", "fr"]}


def test_a_faithful_translation_joins_to_its_gold_sql() -> None:
    kept, dropped, _ = join_translations(
        [DUTCH],
        [_row("q7", "de", "Zeige Artikel aus [V1] mit Preis über [V2].")],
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
            _row("q7", "de", "Zeige Artikel aus Holland mit Preis über [V2]."),
            "placeholder_lost",
        ),
        (
            _row("q7", "de", "Zeige Artikel aus [V1] mit Preis über [V2] [V3]."),
            "placeholder_lost",
        ),
        (_row("q99", "de", "Dutch 5"), "unknown_row"),
        (_row("q7", "xx", "Dutch 5"), "unknown_language"),
    ],
)
def test_a_row_that_fails_a_check_is_dropped_and_counted(
    row: dict[str, str], reason: str
) -> None:
    kept, dropped, _ = join_translations([DUTCH], [row], LANGUAGES)
    assert not kept
    assert dropped == {(row["target_language_code"], reason): 1}


def test_a_literal_the_english_question_lacks_is_not_required() -> None:
    english = Example(
        1, "shop", "Items sold in Spain.", "SELECT * FROM item LIMIT 3", "easy"
    )
    kept, _, _ = join_translations(
        [english], [_row("q1", "fr", "Articles vendus en Espagne.")], LANGUAGES
    )
    assert len(kept) == 1


def test_a_script_or_region_suffix_reads_as_the_base_language() -> None:
    kept, dropped, _ = join_translations(
        [DUTCH],
        [_row("q7", "De-CH", "Zeige Artikel aus [V1] mit Preis über [V2].")],
        LANGUAGES,
    )
    assert not dropped
    assert [k.language for k in kept] == ["de"]


def test_a_repeated_row_is_dropped() -> None:
    same = _row("q7", "de", "[V1] [V2]")
    kept, dropped, _ = join_translations([DUTCH], [same, same], LANGUAGES)
    assert len(kept) == 1
    assert dropped == {("de", "duplicate"): 1}


def test_a_translated_identifier_is_dropped() -> None:
    kept, dropped, _ = join_translations(
        [CODE],
        [_row("q8", "fr", "Montre le nom_article de chaque article.")],
        LANGUAGES,
    )
    assert not kept
    assert dropped == {("fr", "identifier_translated"): 1}
    kept, _, _ = join_translations(
        [CODE], [_row("q8", "fr", "Montre le item_name de chaque article.")], LANGUAGES
    )
    assert len(kept) == 1


SEX = Example(
    2, "shop", "Students with sex Male?", "SELECT * FROM s WHERE sex = 'Male'", "easy"
)


@pytest.mark.parametrize(
    ("language", "prompt", "reason"),
    [
        ("ja", "[V1]の学生は何人ですか。", None),
        ("de", "Wie viele Studenten haben Geschlecht [V1]?", None),
        ("de", "Wie viele Studenten sind Männer?", "placeholder_lost"),
        ("fr", "Combien d'étudiants ont le sexe Male ?", "placeholder_lost"),
        ("fr", "Combien d'étudiants ont le sexe [V1] [V2] ?", "placeholder_lost"),
    ],
)
def test_a_translation_keeps_every_placeholder_and_adds_none(
    language: str, prompt: str, reason: str | None
) -> None:
    kept, dropped, _ = join_translations(
        [SEX], [_row("q2", language, prompt)], (language,)
    )
    assert len(kept) == (reason is None)
    assert dropped == ({(language, reason): 1} if reason is not None else {})
    if reason is None:
        assert "Male" in kept[0].question


@pytest.mark.parametrize(
    ("language", "prompt"),
    [
        ("ja", "Liste der Artikel"),
        ("zh", "Liste der Artikel"),
        ("hi", "Liste der Artikel"),
    ],
)
def test_a_prompt_without_the_script_is_wrong_language(
    language: str, prompt: str
) -> None:
    english = Example(4, "shop", "List the items.", "SELECT 1", "easy")
    kept, dropped, _ = join_translations(
        [english], [_row("q4", language, prompt)], (language,)
    )
    assert not kept
    assert dropped == {(language, "wrong_language"): 1}


@pytest.mark.parametrize(
    ("language", "prompt"),
    [
        ("ja", "列出所有商品的名称。"),
        ("zh", "全ての商品の名前を挙げてください。"),
        ("zh", "List the names of all items 的"),
        ("ja", "List the names of all items の"),
        ("ja", "List the names of all items 商品の"),
    ],
)
def test_a_prompt_in_the_wrong_cjk_language_or_mostly_latin_is_dropped(
    language: str, prompt: str
) -> None:
    english = Example(5, "shop", "List the items.", "SELECT 1", "easy")
    kept, dropped, _ = join_translations(
        [english], [_row("q5", language, prompt)], (language,)
    )
    assert not kept
    assert dropped == {(language, "wrong_language"): 1}


@pytest.mark.parametrize(
    ("language", "prompt"),
    [
        (
            "ja",
            "部署が [V1] で都市が [V2] の従業員の名前を表示。",
        ),
        ("zh", "显示 [V2] 市 [V1] 部门员工的姓名。"),
        ("hi", "[V2] शहर में [V1] विभाग के कर्मचारियों के नाम दिखाएँ।"),
    ],
)
def test_a_prompt_keeping_latin_literals_is_kept(language: str, prompt: str) -> None:
    english = Example(
        6,
        "shop",
        "Show staff in Customer Service in Los Angeles.",
        "SELECT name FROM staff WHERE dept = 'Customer Service' AND c = 'Los Angeles'",
        "easy",
    )
    kept, dropped, _ = join_translations(
        [english], [_row("q6", language, prompt)], (language,)
    )
    assert len(kept) == 1
    assert not dropped


def test_a_row_with_an_unknown_id_is_skipped_before_its_other_fields_are_read() -> None:
    row = {"original_completion": "q99"}
    kept, dropped, _ = join_translations([DUTCH], [row], LANGUAGES)
    assert not kept
    assert sum(dropped.values()) == 1
    assert next(iter(dropped))[1] == "unknown_row"


def test_the_join_table_lists_rows_of_unlisted_languages_as_other(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rows, translated = tmp_path / "rows.jsonl", tmp_path / "translated.jsonl"
    write_examples(rows, [DUTCH])
    _ = translated.write_text(
        "".join(
            json.dumps(row) + "\n"
            for row in (
                _row(
                    "q7", "original", "List items made in [V1] with price above [V2]."
                ),
                _row("q7", "xx", "Dutch 5"),
                _row("q99", "xx", "Dutch 5"),
            )
        ),
        encoding="utf-8",
    )
    main([
        "join",
        "--rows",
        str(rows),
        "--translated",
        str(translated),
        "--languages",
        "de",
        "--out",
        str(tmp_path / "joined.jsonl"),
    ])
    assert 'other {"xx/unknown_language": 1, "xx/unknown_row": 1}' in (
        capsys.readouterr().out
    )


def test_the_adaption_download_is_read_and_original_rows_are_skipped() -> None:
    original = {
        "original_prompt": "List the titles of books that are not published.",
        "original_completion": "q229",
        "target_language": "original",
        "target_language_code": "original",
        "translation_join_id": "02935b63-88c5-433f-bd3a-7163b7fa5604",
    }
    japanese = {
        "original_prompt": "エンジニアの全員よりも年齢が高い人の数を求めよ。",
        "original_completion": "q4432",
        "target_language": "Japanese",
        "target_language_code": "ja",
        "translation_join_id": "2b94fc7e-89e9-4883-ad18-59893cb08c46",
    }
    examples = [
        Example(
            229,
            "book_2",
            "List the titles of books that are not published.",
            "SELECT Title FROM book WHERE Book_ID NOT IN (SELECT 1)",
            "hard",
        ),
        Example(
            4432,
            "network_2",
            "Find the number of people whose age is greater than all engineers.",
            "SELECT count(*) FROM Person WHERE age > (SELECT max(age) FROM person)",
            "hard",
        ),
    ]
    kept, dropped, _ = join_translations(examples, [original, japanese], ("ja",))
    assert [(row.id, row.language) for row in kept] == [(4432, "ja")]
    assert not dropped


def test_drops_are_counted_per_language_and_missing_rows_are_counted() -> None:
    english = [DUTCH, CODE]
    rows = [_row("q7", "de", "Holland [V1]"), _row("q7", "fr", "[V1] [V2]")]
    kept, dropped, missing = join_translations(english, rows, LANGUAGES)
    assert len(kept) == 1
    assert dropped == {("de", "placeholder_lost"): 1}
    assert missing == {"de": 1, "fr": 1}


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
    translated = [_row("q7", "de", "Zeige Artikel aus [V1] mit Preis über [V2].")]
    joined, _, _ = join_translations([DUTCH], translated, LANGUAGES)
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


def test_export_writes_raw_rows_and_holds_out_whole_databases(tmp_path: Path) -> None:
    spider = _spider(tmp_path)
    out = tmp_path / "out"
    export_train([DUTCH], [], spider, out)
    raw = read_jsonl(out / "train-raw.jsonl")
    messages = read_jsonl(out / "train.jsonl")[0]["messages"]
    assert chat_messages(messages[1]["content"], single_turn=True, version="v1") == [
        {"role": "user", "content": raw[0]["prompt"]}
    ]
    assert raw[0]["completion"] == f"```sql\n{DUTCH.query}\n```"
    assert not (out / "holdout-raw.jsonl").exists()
    export_train([DUTCH], [], spider, out, holdout_dbs=1)
    assert read_jsonl(out / "train.jsonl") == []
    assert read_jsonl(out / "train-raw.jsonl") == []
    assert [row["id"] for row in read_jsonl(out / "holdout-raw.jsonl")] == [7]


def test_the_default_eval_keeps_a_separate_system_turn() -> None:
    assert chat_messages("q", single_turn=False, version="v1") == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "q"},
    ]


def test_the_audit_sample_holds_at_most_100_rows_per_language(tmp_path: Path) -> None:
    spider = _spider(tmp_path)
    rows = [
        Example(i, "shop", f"Dutch {i}", "SELECT item_name", "easy") for i in range(150)
    ]
    translated = [_row(f"q{i}", "fr", f"Néerlandais {i}") for i in range(150)]
    joined, _, _ = join_translations(rows, translated, LANGUAGES)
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
    joined, dropped, _ = join_translations(
        [plain], [_row("q9", "de", prompt)], LANGUAGES
    )
    assert joined == []
    assert dropped["de", "untranslated"] == 1


def test_the_cli_runs_select_job_join_and_export(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    spider = _spider(tmp_path)
    rows = tmp_path / "rows.jsonl"
    write_examples(rows, [DUTCH])
    picked, job = tmp_path / "picked.jsonl", tmp_path / "job.jsonl"
    main(["select", "--rows", str(rows), "--out", str(picked), "--count", "1"])
    main(["job", "--rows", str(picked), "--out", str(job), "--languages", "de"])
    translated, joined = tmp_path / "translated.jsonl", tmp_path / "joined.jsonl"
    uploaded = _row("q7", "original", "List items made in [V1] with price above [V2].")
    _ = translated.write_text(
        "".join(
            json.dumps(row) + "\n"
            for row in (uploaded, _row("q7", "de", "Preis [V2] in [V1]"))
        ),
        encoding="utf-8",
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
    table = capsys.readouterr().out
    assert "de 1 0 {}" in table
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
    assert b"\r" not in (tmp_path / "out" / "train.jsonl").read_bytes()


def test_values_become_placeholders_longest_first_and_a_repeat_stays_raw(
    tmp_path: Path,
) -> None:
    example = Example(
        1,
        "shop",
        "Show Clerical Staff, Dallas and Dallas, in 2010 not 20100.",
        "SELECT 1 WHERE a = 'Clerical Staff' AND b = 'Dallas' AND y = 2010",
        "easy",
    )
    write_job([example], tmp_path / "job.jsonl", LANGUAGES)
    assert read_jsonl(tmp_path / "job.jsonl")[0]["prompt"] == (
        "Show [V1], Dallas and Dallas, in [V2] not 20100."
    )


def test_a_value_inside_a_longer_word_is_left_alone(tmp_path: Path) -> None:
    example = Example(
        1, "shop", "Count the Staffers.", "SELECT 1 WHERE a = 'Staff'", "easy"
    )
    write_job([example], tmp_path / "job.jsonl", LANGUAGES)
    assert read_jsonl(tmp_path / "job.jsonl")[0]["prompt"] == example.question


@pytest.mark.parametrize(
    "case", read_jsonl(Path(__file__).parent / "real_placeholder_rows.jsonl")
)
def test_a_real_placeholder_row_is_put_back_with_the_english_casing(
    case: dict[str, Any],
) -> None:
    example, row = Example(**case["example"]), case["row"]
    language = row["target_language_code"]
    kept, dropped, _ = join_translations([example], [row], (language,))
    assert not dropped
    assert kept[0].question == case["restored"]


def test_a_one_letter_value_or_a_repeat_stays_raw_but_a_digit_and_a_single_word_swap(
    tmp_path: Path,
) -> None:
    cases = [
        ("Who got a grade A in code 10018?", "grade = 'A' AND code = 10018"),
        ("Registries with code 'Electoral' or electoral?", "code = 'Electoral'"),
        ("Top 3 schools in Tax?", "n = 3 AND t = 'Tax'"),
        ("Students with sex M?", "sex = 'M'"),
    ]
    examples = [
        Example(i, "shop", question, f"SELECT x WHERE {where}", "easy")
        for i, (question, where) in enumerate(cases, 1)
    ]
    write_job(examples, tmp_path / "job.jsonl", LANGUAGES)
    assert [row["prompt"] for row in read_jsonl(tmp_path / "job.jsonl")] == [
        "Who got a grade A in code [V1]?",
        "Registries with code 'Electoral' or electoral?",
        "Top [V2] schools in [V1]?",
        "Students with sex M?",
    ]


def test_a_placeholder_glued_to_a_word_is_dropped_as_literal_changed() -> None:
    beds = Example(
        3, "shop", "Rooms with king bed?", "SELECT x WHERE a = 'king'", "easy"
    )
    kept, dropped, _ = join_translations(
        [beds], [_row("q3", "de", "Räume mit [V1]bett?")], ("de",)
    )
    assert not kept
    assert dropped == {("de", "literal_changed"): 1}


def test_a_row_uploaded_with_other_placeholders_than_today_is_dropped() -> None:
    old = "List items made in [V2] with price above [V1]."
    rows = [
        _row("q7", "original", old),
        _row("q7", "de", "Zeige Artikel aus [V2] mit Preis über [V1]."),
    ]
    kept, dropped, _ = join_uploaded([DUTCH], rows, ("de",))
    assert not kept
    assert dropped == {("de", "upload_mismatch"): 1}


def test_a_translation_with_no_original_row_is_dropped() -> None:
    rows = [_row("q7", "de", "Zeige Artikel aus [V1] mit Preis über [V2].")]
    kept, dropped, _ = join_uploaded([DUTCH], rows, ("de",))
    assert not kept
    assert dropped == {("de", "original_missing"): 1}


def test_a_null_prompt_or_language_is_dropped_and_counted() -> None:
    rows: list[dict[str, str | None]] = [
        {**_row("q7", "de", ""), "original_prompt": None},
        {**_row("q7", "de", "x"), "target_language_code": None},
    ]
    kept, dropped, missing = join_translations([DUTCH], rows, LANGUAGES)
    assert not kept
    assert dropped == {("de", "missing_value"): 1, ("", "missing_value"): 1}
    assert missing == {"fr": 1}
