"""Tests for the v2 prompt and the v2 training data build."""

import json
import random
import sqlite3
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest

from sqlpilot import traindata
from sqlpilot.pilot import (
    SYSTEM_PROMPT,
    SYSTEM_PROMPTS,
    Question,
    RunOptions,
    build_prompt,
    chat_messages,
    run,
    schema_of,
)
from sqlpilot.spiderdata import read_jsonl
from sqlpilot.traindata import (
    JACCARD,
    DevQuestions,
    Options,
    Report,
    Row,
    build,
    completion_of,
    iter_json_array,
    make_counter,
    normal,
    training_prompt,
    trim_tables,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path


FOREVER = (
    "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c)"
    " SELECT count(*) FROM c"
)


def make_db(path: Path, statements: list[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    for statement in statements:
        _ = connection.execute(statement)
    connection.commit()
    connection.close()
    return path


def singer_db(root: Path, name: str = "music") -> Path:
    return make_db(
        root / name / f"{name}.sqlite",
        [
            "CREATE TABLE singer (id INTEGER PRIMARY KEY, name TEXT, note TEXT)",
            (
                "INSERT INTO singer VALUES (1, 'Ann', NULL), (2, 'Bob', NULL),"
                " (3, 'Ann', NULL), (4, 'Cy', NULL), (5, 'Di', NULL)"
            ),
        ],
    )


def test_the_example_values_are_the_first_three_distinct_and_non_null(
    tmp_path: Path,
) -> None:
    schema = schema_of(singer_db(tmp_path), "v2")
    assert "-- id: 1, 2, 3\n" in schema + "\n"
    assert "-- name: 'Ann', 'Bob', 'Cy'" in schema
    assert "-- note" not in schema


def test_a_value_is_cut_to_60_characters_and_kept_on_one_line(tmp_path: Path) -> None:
    db = make_db(
        tmp_path / "a.sqlite",
        ["CREATE TABLE t (c TEXT)", "INSERT INTO t VALUES ('" + "x\ny" * 40 + "')"],
    )
    line = schema_of(db, "v2").splitlines()[-1]
    assert len(line.removeprefix("-- c: '").removesuffix("'")) == 60


def test_a_run_builds_each_database_schema_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = singer_db(tmp_path)
    calls: list[Path] = []
    real = schema_of

    def counting(path: Path, version: str = "v1") -> str:
        calls.append(path)
        return real(path, version)

    monkeypatch.setattr("sqlpilot.pilot.schema_of", counting)
    questions = [Question(n, "bird", db, "q", "SELECT 1", "") for n in range(5)]
    run(
        questions,
        lambda prompts: ["SELECT 1"] * len(prompts),
        tmp_path / "out.jsonl",
        2,
    )
    assert calls == [db]


def test_the_sampler_takes_no_question() -> None:
    code = schema_of.__code__
    assert code.co_varnames[: code.co_argcount] == ("db_path", "version", "tables")


def test_v1_schema_has_no_values_and_v1_prompt_stays_reachable(tmp_path: Path) -> None:
    db = singer_db(tmp_path)
    assert "--" not in schema_of(db, "v1")
    assert SYSTEM_PROMPTS["v1"] == SYSTEM_PROMPT
    assert "strftime" in SYSTEM_PROMPTS["v2"]
    assert SYSTEM_PROMPTS["v2"].startswith(SYSTEM_PROMPT)
    assert chat_messages("q", single_turn=False, version="v1")[0]["content"] == (
        SYSTEM_PROMPT
    )


def test_the_schema_keeps_only_the_named_tables(tmp_path: Path) -> None:
    db = make_db(tmp_path / "a.sqlite", ["CREATE TABLE a (x)", "CREATE TABLE b (y)"])
    schema = schema_of(db, "v2", {"b"})
    assert "CREATE TABLE b" in schema
    assert "CREATE TABLE a" not in schema


def test_the_exported_prompt_is_the_one_the_scorer_sends(tmp_path: Path) -> None:
    db = singer_db(tmp_path)
    row = Row(
        "bird", "en", "music", db, "How many singers?", "singer refers to id", "x"
    )
    exported = training_prompt(schema_of(db, "v2"), row)
    seen: list[str] = []

    def generate(prompts: list[str]) -> list[str]:
        seen.extend(prompts)
        return ["SELECT 1"] * len(prompts)

    question = Question(0, "bird", db, row.question, "SELECT 1", row.hint)
    run(
        [question], generate, tmp_path / "out.jsonl", 1, RunOptions(prompt_version="v2")
    )
    scored = chat_messages(seen[0], single_turn=True)[0]["content"]
    assert exported == scored
    assert "Hint: singer refers to id" in scored
    assert build_prompt("s", "q") in training_prompt(
        "s", Row("spider", "en", "d", db, "q", "", "x")
    )


def test_a_v1_run_scores_with_the_v1_prompt(tmp_path: Path) -> None:
    db = singer_db(tmp_path)
    seen: list[str] = []

    def generate(prompts: list[str]) -> list[str]:
        seen.extend(prompts)
        return ["SELECT 1"] * len(prompts)

    question = Question(0, "bird", db, "q", "SELECT 1")
    run([question], generate, tmp_path / "o.jsonl", 1, RunOptions(prompt_version="v1"))
    assert "--" not in seen[0]


def test_an_array_is_streamed_across_chunk_boundaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    items = [{"a": i, "t": "é" * i} for i in range(30)]
    path = tmp_path / "d.json"
    _ = path.write_text(json.dumps(items, indent=2), encoding="utf-8")
    monkeypatch.setattr(traindata, "CHUNK_CHARS", 37)
    assert list(iter_json_array(path)) == items


def test_near_duplicates_are_found_like_a_brute_force_search() -> None:
    rng = random.Random(1)  # ruff: ignore[suspicious-non-cryptographic-random-usage] - a test sample
    words = [f"w{n}" for n in range(14)]
    dev = [" ".join(rng.sample(words, rng.randint(8, 12))) for _ in range(40)]
    index = DevQuestions(dev)
    sets = [frozenset(q.split()) for q in dev]
    for _ in range(300):
        tokens = frozenset(rng.sample(words, rng.randint(8, 13)))
        brute = any(len(tokens & s) / len(tokens | s) >= JACCARD for s in sets)
        assert (index.match(" ".join(tokens)) is not None) == brute


def test_exact_matches_ignore_case_and_punctuation() -> None:
    index = DevQuestions(["How many singers do we have?"])
    assert index.match("HOW many singers do we have!") == "exact"
    assert index.match("How many dancers do we have?") is None
    assert normal("Zürich, 1!") == "zürich 1"


def test_trimming_keeps_used_tables_and_two_neighbours(tmp_path: Path) -> None:
    db = make_db(
        tmp_path / "a.sqlite",
        [
            "CREATE TABLE a (id INTEGER PRIMARY KEY)",
            "CREATE TABLE b (id INTEGER PRIMARY KEY, a_id INTEGER REFERENCES a(id))",
            "CREATE TABLE c (id INTEGER PRIMARY KEY, a_id INTEGER REFERENCES a(id))",
            "CREATE TABLE d (id INTEGER PRIMARY KEY, a_id INTEGER REFERENCES a(id))",
            "CREATE TABLE e (id INTEGER PRIMARY KEY)",
        ],
    )
    assert trim_tables(db, "SELECT * FROM a") == {"a", "b", "c"}
    assert trim_tables(db, "SELECT * FROM e") == {"e"}


def test_the_estimate_counts_three_characters_a_token() -> None:
    count, name = make_counter(None)
    assert count(["abcdefg", ""]) == [3, 0]
    assert "estimate" in name


def dev_files(tmp_path: Path) -> tuple[Path, Path]:
    spider_dev = tmp_path / "spider_dev.json"
    bird_dev = tmp_path / "bird_dev.json"
    _ = spider_dev.write_text(
        json.dumps([{"db_id": "x", "question": "How many singers are there?"}])
    )
    _ = bird_dev.write_text(
        json.dumps([{"db_id": "formula_1", "question": "Which driver won in Monaco?"}])
    )
    return spider_dev, bird_dev


def jsonl(path: Path, rows: Sequence[Mapping[str, object]]) -> Path:
    _ = path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def fixture_options(
    tmp_path: Path,
    *,
    per_language: int | None = None,
    bird_translated: Path | None = None,
    synsql_count: int = 4,
) -> Options:
    spider_dev, bird_dev = dev_files(tmp_path)
    spider = tmp_path / "spider"
    for name in ("music", "formula_1"):
        _ = make_db(
            spider / "database" / name / f"{name}.sqlite",
            [
                "CREATE TABLE singer (id INTEGER PRIMARY KEY, name TEXT)",
                "INSERT INTO singer VALUES (1, 'Ann'), (2, 'Bob')",
                "CREATE TABLE empty_t (id INTEGER)",
            ],
        )
    bird_db = tmp_path / "bird_db"
    _ = singer_db(bird_db, "shop")
    synsql_db = tmp_path / "syn_db"
    _ = singer_db(synsql_db, "syn")
    english = jsonl(
        tmp_path / "picked.jsonl",
        [
            {
                "id": 1,
                "db_id": "music",
                "question": "Name the singers.",
                "query": "SELECT name FROM singer",
                "hardness": "easy",
            },
            {
                "id": 2,
                "db_id": "music",
                "question": "How many singers are there?",
                "query": "SELECT count(*) FROM singer",
                "hardness": "easy",
            },
        ],
    )
    joined = jsonl(
        tmp_path / "joined.jsonl",
        [
            {
                "id": 1,
                "db_id": "music",
                "language": lang,
                "question_en": "Name the singers.",
                "question": q,
                "query": "SELECT name FROM singer",
                "hardness": "easy",
            }
            for lang, q in (("de", "Nenne die Sänger."), ("fr", "Nomme les chanteurs."))
        ]
        + [
            {
                "id": 3,
                "db_id": "formula_1",
                "language": "de",
                "question_en": "x",
                "question": "Wer?",
                "query": "SELECT name FROM singer",
                "hardness": "easy",
            },
            {
                "id": 4,
                "db_id": "music",
                "language": "de",
                "question_en": "none",
                "question": "Keine.",
                "query": "SELECT id FROM empty_t",
                "hardness": "easy",
            },
        ],
    )
    bird = jsonl(
        tmp_path / "bird.jsonl",
        [
            {
                "db_id": "shop",
                "question": "Who is the singer called Bob?",
                "evidence": "Bob refers to name = 'Bob'",
                "SQL": "SELECT id FROM singer WHERE name = 'Bob'",
            },
            {
                "db_id": "shop",
                "question": "Which driver won in Monaco?",
                "evidence": "",
                "SQL": "SELECT id FROM singer",
            },
        ],
    )
    synsql = tmp_path / "syn.json"
    _ = synsql.write_text(
        json.dumps([
            {
                "db_id": "syn",
                "sql_complexity": kind,
                "question": f"Syn question {n}?",
                "external_knowledge": "",
                "cot": "long",
                "sql": "SELECT name FROM singer",
            }
            for n, kind in enumerate(["Simple", "Moderate", "Moderate", "Complex"])
        ])
    )
    return Options(
        out_dir=tmp_path / "out",
        spider=spider,
        spider_joined=joined,
        spider_english=english,
        bird=bird,
        bird_db=bird_db,
        synsql=synsql,
        synsql_db=synsql_db,
        spider_dev=spider_dev,
        bird_dev=bird_dev,
        synsql_count=synsql_count,
        per_language=per_language,
        bird_translated=bird_translated,
    )


def run_build(
    options: Options,
) -> tuple[Report, list[dict[str, Any]], list[dict[str, Any]]]:
    report = build(options)
    train = read_jsonl(options.out_dir / "train-raw.jsonl")
    manifest = read_jsonl(options.out_dir / "manifest.jsonl")
    return report, train, manifest


def test_the_build_applies_every_filter(tmp_path: Path) -> None:
    report, train, manifest = run_build(fixture_options(tmp_path))
    drops = report.dropped
    assert drops["bird_dev_database/spider"] == 1  # formula_1
    assert drops["dev_question_exact/spider"] == 1  # the dev question, English pick
    assert drops["dev_question_exact/bird"] == 1
    assert drops["gold_no_rows/spider"] == 1
    assert len(train) == len(manifest)
    languages = sorted(str(m["language"]) for m in manifest if m["source"] == "spider")
    assert languages == ["de", "en", "fr"]
    assert {m["licence"] for m in manifest if m["source"] == "synsql"} == {"Apache-2.0"}
    assert sum(1 for m in manifest if m["source"] == "synsql") == 4
    prompts = [str(t["prompt"]) for t in train]
    assert not any("Monaco" in p or "How many singers are there?" in p for p in prompts)
    assert all(str(t["completion"]).startswith("```sql\n") for t in train)
    assert all(m["tokens"] for m in manifest)
    bird = next(t for t in train if "called Bob" in str(t["prompt"]))
    assert "Hint: Bob refers to name = 'Bob'" in str(bird["prompt"])
    assert completion_of("SELECT 1") == "```sql\nSELECT 1\n```"


def test_the_per_language_cap_keeps_every_language_at_most_that_many(
    tmp_path: Path,
) -> None:
    report = build(fixture_options(tmp_path, per_language=1))
    assert report.loaded["spider"] == 2 + 1 + 1


def test_a_translated_bird_file_adds_its_language(tmp_path: Path) -> None:
    translated = jsonl(
        tmp_path / "tr.jsonl",
        [
            {
                "db_id": "shop",
                "question": "Wer ist Sänger Bob?",
                "evidence": "Bob = 'Bob'",
                "SQL": "SELECT id FROM singer WHERE name = 'Bob'",
                "language": "de",
                "source_index": 0,
            }
        ],
    )
    _, _, manifest = run_build(fixture_options(tmp_path, bird_translated=translated))
    assert [m["language"] for m in manifest if m["source"] == "bird"].count("de") == 1


def test_a_source_that_yields_no_rows_fails_the_build(tmp_path: Path) -> None:
    options = fixture_options(tmp_path)
    options = replace(options, spider=tmp_path / "wrong-place")
    with pytest.raises(ValueError, match="spider"):
        _ = build(options)


def test_the_cap_counts_the_prompt_and_the_completion_together(tmp_path: Path) -> None:
    db = singer_db(tmp_path)
    row = Row("spider", "en", "music", db, "How many singers?", "", "SELECT 1")
    prompt = training_prompt(schema_of(db, traindata.VERSION), row)
    total = len(prompt) + len(completion_of(row.sql))

    def count(texts: list[str]) -> list[int]:
        return [len(t) for t in texts]

    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(traindata.CAPS, "spider", total - 1)
        report = Report()
        assert traindata.cap_tokens([row], count, report) == []
        assert report.dropped["over_token_cap/spider"] == 1
        patch.setitem(traindata.CAPS, "spider", total)
        assert len(traindata.cap_tokens([row], count, Report())) == 1


def test_a_synsql_difficulty_is_cut_to_its_share(tmp_path: Path) -> None:
    report, _, manifest = run_build(fixture_options(tmp_path, synsql_count=2))
    assert sum(1 for m in manifest if m["source"] == "synsql") <= 2
    assert report.dropped["not_sampled/synsql"] >= 1


def test_a_slow_gold_query_is_dropped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(traindata, "QUERY_TIMEOUT_SECONDS", 0.05)
    options = fixture_options(tmp_path)
    slow = jsonl(
        tmp_path / "slow.jsonl",
        [
            {
                "db_id": "shop",
                "question": "Slow one?",
                "evidence": "",
                "SQL": FOREVER,
            }
        ],
    )
    report, _, _ = run_build(replace(options, bird=slow))
    assert report.dropped["gold_timeout/bird"] == 1


def test_the_token_cap_trims_a_bird_schema_and_drops_the_rest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    options = fixture_options(tmp_path)
    wide = [
        f"CREATE TABLE pad{n} (" + ", ".join(f"c{k} TEXT" for k in range(30)) + ")"
        for n in range(60)
    ]
    (options.bird_db / "shop" / "shop.sqlite").unlink()
    _ = make_db(
        options.bird_db / "shop" / "shop.sqlite",
        [
            "CREATE TABLE singer (id INTEGER PRIMARY KEY, name TEXT)",
            "INSERT INTO singer VALUES (1, 'Bob')",
            *wide,
        ],
    )
    monkeypatch.setitem(traindata.CAPS, "bird", 600)
    monkeypatch.setitem(traindata.CAPS, "spider", 20)
    report, train, manifest = run_build(options)
    assert report.trimmed == 1
    bird = next(t for t in train if "called Bob" in str(t["prompt"]))
    assert "pad0" not in str(bird["prompt"])
    assert report.dropped["over_token_cap/spider"] >= 1
    assert all(m["source"] != "spider" for m in manifest)
