"""The Kaggle pilot script, run with a stub generator on tiny fixtures."""

import contextlib
import json
import re
import sqlite3
import types
from collections import UserDict
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

import pytest

from sqlpilot.pilot import (
    MODEL_ID,
    PORTUGUESE_URL,
    GenerationOutOfMemoryError,
    Generator,
    Question,
    RunOptions,
    build_prompt,
    check_paths,
    dev_file,
    extract_sql,
    fetch,
    limit_questions,
    load_bird,
    load_questions,
    main,
    run,
    schema_of,
)

if TYPE_CHECKING:
    from collections.abc import Callable


@pytest.fixture
def db(tmp_path: Path) -> Path:
    path = tmp_path / "db.sqlite"
    connection = sqlite3.connect(path)
    _ = connection.execute("CREATE TABLE singer (id INTEGER, name TEXT)")
    _ = connection.execute("CREATE TABLE concert (id INTEGER, singer_id INTEGER)")
    _ = connection.executemany(
        "INSERT INTO singer VALUES (?, ?)", [(1, "Ann"), (2, "Bob")]
    )
    connection.commit()
    connection.close()
    return path


def questions(db: Path) -> list[Question]:
    return [
        Question(i, language, db, f"question {i}", "SELECT name FROM singer")
        for language in ("en", "de")
        for i in range(3)
    ]


def test_the_schema_is_the_create_statements_in_the_benchmark_layout(
    tmp_path: Path,
) -> None:
    path = tmp_path / "crlf.sqlite"
    connection = sqlite3.connect(path)
    _ = connection.execute(
        "CREATE TABLE a (id INTEGER PRIMARY KEY AUTOINCREMENT,\r\n x TEXT)"
    )
    _ = connection.execute("CREATE TABLE b (id INTEGER)")
    _ = connection.execute("INSERT INTO a (x) VALUES ('y')")
    connection.commit()
    connection.close()
    assert schema_of(path) == (
        "CREATE TABLE a (id INTEGER PRIMARY KEY AUTOINCREMENT,\n x TEXT)\n\n"
        "CREATE TABLE sqlite_sequence(name,seq)\n\n"
        "CREATE TABLE b (id INTEGER)"
    )


def test_the_prompt_has_the_schema_a_empty_hint_and_the_question() -> None:
    prompt = build_prompt("CREATE TABLE t (a INTEGER);", "Wie viele Sänger gibt es?")
    assert "CREATE TABLE t (a INTEGER);" in prompt
    assert "Wie viele Sänger gibt es?" in prompt
    assert "Hint: None" in prompt


@pytest.mark.parametrize(
    ("output", "sql"),
    [
        ("```sql\nSELECT 1\n```", "SELECT 1"),
        ("```SQL\nSELECT a,\n  b FROM t;\nSELECT 2;\n```", "SELECT a, b FROM t"),
        ("```sql\nSELECT 1\n``` then ```sql\nSELECT 2\n```", "SELECT 2"),
        ("```sql\nSELECT 1 -- note\n/* x */ FROM t\n```", "SELECT 1 FROM t"),
        ("```sqlite\nSELECT 1\n```", "SELECT 1"),
        ("```\nSELECT 1\n```", "SELECT 1"),
        ("```sql SELECT 1```", "SELECT 1"),
        ("```SELECT\nname FROM t```", "SELECT name FROM t"),
        ("```postgresql\nSELECT 1```", "SELECT 1"),
        ("```sql\nSELECT [a;b] FROM t; SELECT 2```", "SELECT [a;b] FROM t"),
        ("```sql\nSELECT `a;b` FROM t; SELECT 2```", "SELECT `a;b` FROM t"),
        ("```sql\nSELECT 'x;y'; SELECT 2\n```", "SELECT 'x;y'"),
        ('```sql\nSELECT "a;b" FROM t;\n```', 'SELECT "a;b" FROM t'),
        ("SELECT 1", ""),
        ("```sql\nSELECT 1", ""),
    ],
)
def test_the_sql_is_extracted_from_the_model_output(output: str, sql: str) -> None:
    assert extract_sql(output) == sql


@pytest.mark.parametrize(
    ("output", "sql"),
    [
        (
            'SELECT Airline FROM airlines WHERE Abbreviation = "UAL"',
            'SELECT Airline FROM airlines WHERE Abbreviation = "UAL"',
        ),
        (
            "SELECT name FROM shop WHERE shop_id NOT IN (SELECT shop_id FROM hiring)",
            "SELECT name FROM shop WHERE shop_id NOT IN (SELECT shop_id FROM hiring)",
        ),
        ("SELECT 1; SELECT 2", "SELECT 1"),
        ("SELECT 1\n```", "SELECT 1"),
        ("```sql\nSELECT name FROM singer", "SELECT name FROM singer"),
    ],
)
def test_a_bare_answer_is_the_sql_only_when_asked(output: str, sql: str) -> None:
    assert not extract_sql(output)
    assert extract_sql(output, bare=True) == sql


def test_a_fenced_answer_is_the_same_with_or_without_bare() -> None:
    output = "```sql\nSELECT 3\n```"
    assert extract_sql(output, bare=True) == extract_sql(output) == "SELECT 3"


def test_a_run_takes_bare_answers_only_when_asked(tmp_path: Path, db: Path) -> None:
    def generate(prompts: list[str]) -> list[str]:
        return ["SELECT name FROM singer"] * len(prompts)

    def predictions(path: Path) -> set[str]:
        return {
            json.loads(x)["prediction"] for x in path.read_text("utf-8").splitlines()
        }

    plain = tmp_path / "plain.jsonl"
    bare = tmp_path / "bare.jsonl"
    run(questions(db), generate, plain, batch_size=4)
    run(questions(db), generate, bare, batch_size=4, options=RunOptions(bare_sql=True))
    assert predictions(plain) == {""}
    assert predictions(bare) == {"SELECT name FROM singer"}


def test_an_output_too_long_to_parse_extracts_nothing() -> None:
    output = "```sql\nSELECT a FROM t WHERE " + "a = 1 OR " * 3000 + "a = 1\n```"
    assert not extract_sql(output)


def test_a_run_writes_one_line_per_question_with_the_fields_needed(
    tmp_path: Path, db: Path
) -> None:
    out = tmp_path / "predictions.jsonl"

    def generate(prompts: list[str]) -> list[str]:
        return [
            "```sql\nSELECT name FROM singer\n```"
            if "question 0" in p
            else "```sql\nSELECT 1\n```"
            for p in prompts
        ]

    run(questions(db), generate, out, batch_size=4)
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 6
    assert set(rows[0]) == {
        "id",
        "language",
        "prediction",
        "gold",
        "correct",
        "seconds",
        "batch_size",
        "dtype",
    }
    assert {(r["language"], r["id"]): r["correct"] for r in rows} == {
        (language, i): i == 0 for language in ("en", "de") for i in range(3)
    }
    assert all(r["seconds"] >= 0 for r in rows)
    assert b"\r" not in out.read_bytes()


def test_a_run_refuses_to_continue_a_file_of_another_precision(
    tmp_path: Path, db: Path
) -> None:
    out = tmp_path / "predictions.jsonl"

    def generate(prompts: list[str]) -> list[str]:
        return ["SELECT 1"] * len(prompts)

    run(questions(db), generate, out, batch_size=4)
    rows = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    assert {r["dtype"] for r in rows} == {"float16"}
    before = out.read_bytes()
    with pytest.raises(ValueError, match="holds float16 rows, not bfloat16"):
        run(questions(db), generate, out, 4, RunOptions(dtype="bfloat16"))
    assert out.read_bytes() == before
    legacy = [{k: v for k, v in r.items() if k != "dtype"} for r in rows]
    _ = out.write_text("".join(json.dumps(r) + "\n" for r in legacy), encoding="utf-8")
    run(questions(db), generate, out, 4)
    with pytest.raises(ValueError, match="holds float16 rows"):
        run(questions(db), generate, out, 4, RunOptions(dtype="bfloat16"))


def test_the_raw_output_is_written_only_when_asked(tmp_path: Path, db: Path) -> None:
    def generate(prompts: list[str]) -> list[str]:
        return ["SELECT 1\n```"] * len(prompts)

    plain = tmp_path / "plain.jsonl"
    kept = tmp_path / "kept.jsonl"
    run(questions(db), generate, plain, batch_size=4)
    run(questions(db), generate, kept, batch_size=4, options=RunOptions(keep_raw=True))
    plain_rows = [json.loads(x) for x in plain.read_text("utf-8").splitlines()]
    kept_rows = [json.loads(x) for x in kept.read_text("utf-8").splitlines()]
    assert all("raw" not in r for r in plain_rows)
    assert {r["raw"] for r in kept_rows} == {"SELECT 1\n```"}


def test_a_run_cut_short_resumes_without_repeating_finished_questions(
    tmp_path: Path, db: Path
) -> None:
    out = tmp_path / "predictions.jsonl"
    calls: list[int] = []

    def breaks_on_the_second_batch(prompts: list[str]) -> list[str]:
        calls.append(len(prompts))
        if len(calls) == 2:
            raise KeyboardInterrupt
        return ["```sql\nSELECT name FROM singer\n```"] * len(prompts)

    with pytest.raises(KeyboardInterrupt):
        run(questions(db), breaks_on_the_second_batch, out, batch_size=2)
    assert len(out.read_text(encoding="utf-8").splitlines()) == 2

    resumed: list[int] = []

    def finishes(prompts: list[str]) -> list[str]:
        resumed.append(len(prompts))
        return ["SELECT name FROM singer"] * len(prompts)

    run(questions(db), finishes, out, batch_size=2)
    assert sum(resumed) == 4
    keys = [
        (r["language"], r["id"])
        for r in map(json.loads, out.read_text(encoding="utf-8").splitlines())
    ]
    assert len(keys) == len(set(keys)) == 6


def test_a_batch_that_runs_out_of_memory_is_split_and_every_question_is_answered(
    tmp_path: Path, db: Path
) -> None:
    out = tmp_path / "predictions.jsonl"
    seen: list[int] = []

    def fails_once_on_a_full_batch(prompts: list[str]) -> list[str]:
        seen.append(len(prompts))
        if len(seen) == 1:
            raise GenerationOutOfMemoryError
        return ["```sql\nSELECT name FROM singer\n```"] * len(prompts)

    run(questions(db), fails_once_on_a_full_batch, out, batch_size=4)
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert seen[:3] == [4, 2, 2]
    assert len(rows) == 6
    assert all(r["correct"] and "error" not in r for r in rows)


def test_the_gold_query_still_runs_for_a_question_that_ran_out_of_memory(
    tmp_path: Path, db: Path
) -> None:
    broken = [Question(0, "en", db, "question 0", "SELECT nope FROM nowhere")]

    def fails(_prompts: list[str]) -> list[str]:
        raise GenerationOutOfMemoryError

    with pytest.raises(ValueError, match="gold query failed"):
        run(broken, fails, tmp_path / "predictions.jsonl", batch_size=1)


def test_a_question_that_always_runs_out_of_memory_is_wrong_and_the_run_goes_on(
    tmp_path: Path, db: Path
) -> None:
    out = tmp_path / "predictions.jsonl"

    def fails_on_question_1(prompts: list[str]) -> list[str]:
        if any("question 1" in p for p in prompts):
            raise GenerationOutOfMemoryError
        return ["```sql\nSELECT name FROM singer\n```"] * len(prompts)

    run(questions(db), fails_on_question_1, out, batch_size=3)
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 6
    for r in rows:
        if r["id"] == 1:
            assert r["error"] == "oom"
            assert not r["prediction"]
            assert r["correct"] is False
        else:
            assert r["correct"] is True
            assert "error" not in r


def test_questions_are_read_from_the_dev_files_without_downloading_what_exists(
    tmp_path: Path, db: Path
) -> None:
    for language in ("en", "de"):
        path = tmp_path / f"multispider/with_english_value/dev_{language}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        _ = path.write_text(
            json.dumps([
                {"db_id": "d", "question": f"q-{language}", "query": "SELECT 1"}
            ]),
            encoding="utf-8",
        )
    target = tmp_path / "spider/database/d/d.sqlite"
    target.parent.mkdir(parents=True)
    _ = target.write_bytes(db.read_bytes())
    loaded = load_questions(tmp_path, ("en", "de"))
    assert [(q.id, q.language, q.question, q.gold, q.db_path) for q in loaded] == [
        (0, "en", "q-en", "SELECT 1", target),
        (0, "de", "q-de", "SELECT 1", target),
    ]
    assert fetch("spider/database/d/d.sqlite", tmp_path) == target


def test_answers_stay_with_their_own_question_after_a_split(
    tmp_path: Path, db: Path
) -> None:
    out = tmp_path / "predictions.jsonl"
    asked = [
        Question(i, language, db, f"{language} question {i}", "SELECT 1")
        for language in ("en", "de")
        for i in range(3)
    ]

    def echoes_and_fails_on_en_2(prompts: list[str]) -> list[str]:
        if any("en question 2" in p for p in prompts):
            raise GenerationOutOfMemoryError
        found = [re.search(r"Question: (.*)$", p) for p in prompts]
        return [f"```sql\nSELECT '{m.group(1)}'\n```" for m in found if m]

    run(asked, echoes_and_fails_on_en_2, out, batch_size=3)
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 6
    for r in rows:
        if (r["language"], r["id"]) == ("en", 2):
            assert r["error"] == "oom"
        else:
            assert r["prediction"] == f"SELECT '{r['language']} question {r['id']}'"


class FakeOutOfMemoryError(Exception):
    pass


class FakeBatch(UserDict[str, Any]):
    def to(self, _device: str) -> FakeBatch:
        return self


@pytest.mark.parametrize(
    "error",
    [
        FakeOutOfMemoryError(),
        RuntimeError("CUBLAS_STATUS_ALLOC_FAILED when calling"),
        RuntimeError("GET was unable to find an engine to execute this computation"),
        RuntimeError("bad allocation"),
    ],
)
def test_a_torch_out_of_memory_becomes_a_generation_out_of_memory(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    torch = types.SimpleNamespace(
        float16="float16",
        inference_mode=contextlib.nullcontext,
        cuda=types.SimpleNamespace(OutOfMemoryError=FakeOutOfMemoryError),
    )

    class Model:
        def to(self, _device: str) -> Model:
            return self

        def eval(self) -> Model:
            return self

        @staticmethod
        def generate(**_kwargs: object) -> None:
            raise error

    class Tokenizer:
        @staticmethod
        def apply_chat_template(*_args: object, **_kwargs: object) -> str:
            return "text"

        def __call__(self, *_args: object, **_kwargs: object) -> FakeBatch:
            return FakeBatch(input_ids=types.SimpleNamespace(shape=(1, 1)))

    def load_tokenizer(*_args: object, **_kwargs: object) -> Tokenizer:
        return Tokenizer()

    def load_model(*_args: object, **_kwargs: object) -> Model:
        return Model()

    transformers = types.SimpleNamespace(
        AutoTokenizer=types.SimpleNamespace(from_pretrained=load_tokenizer),
        AutoModelForImageTextToText=types.SimpleNamespace(from_pretrained=load_model),
    )
    modules = {"torch": torch, "transformers": transformers}
    monkeypatch.setattr("sqlpilot.pilot.importlib.import_module", modules.__getitem__)
    with pytest.raises(GenerationOutOfMemoryError):
        _ = Generator()(["prompt"])


def test_decoding_ignores_the_models_own_repetition_penalty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, object] = {}

    class Output:
        def __getitem__(self, _key: object) -> object:
            return object()

    torch = types.SimpleNamespace(
        float16="float16",
        inference_mode=contextlib.nullcontext,
        cuda=types.SimpleNamespace(OutOfMemoryError=FakeOutOfMemoryError),
    )

    class Model:
        def to(self, _device: str) -> Model:
            return self

        def eval(self) -> Model:
            return self

        @staticmethod
        def generate(**kwargs: object) -> Output:
            seen.update(kwargs)
            return Output()

    class Tokenizer:
        @staticmethod
        def apply_chat_template(*_args: object, **_kwargs: object) -> str:
            return "text"

        def __call__(self, *_args: object, **_kwargs: object) -> FakeBatch:
            return FakeBatch(input_ids=types.SimpleNamespace(shape=(1, 1)))

        @staticmethod
        def batch_decode(*_args: object, **_kwargs: object) -> list[str]:
            return ["SELECT 1"]

    def load_tokenizer(*_args: object, **_kwargs: object) -> Tokenizer:
        return Tokenizer()

    def load_model(*_args: object, **_kwargs: object) -> Model:
        return Model()

    transformers = types.SimpleNamespace(
        AutoTokenizer=types.SimpleNamespace(from_pretrained=load_tokenizer),
        AutoModelForImageTextToText=types.SimpleNamespace(from_pretrained=load_model),
    )
    modules = {"torch": torch, "transformers": transformers}
    monkeypatch.setattr("sqlpilot.pilot.importlib.import_module", modules.__getitem__)
    assert Generator()(["prompt"]) == ["SELECT 1"]
    assert seen["repetition_penalty"] == pytest.approx(1.0)
    assert seen["do_sample"] is False


def test_later_batches_start_at_the_size_that_worked(tmp_path: Path, db: Path) -> None:
    out = tmp_path / "predictions.jsonl"
    seen: list[int] = []

    def fits_four(prompts: list[str]) -> list[str]:
        seen.append(len(prompts))
        if len(prompts) > 4:
            raise GenerationOutOfMemoryError
        return ["SELECT name FROM singer"] * len(prompts)

    many = [Question(i, "en", db, f"question {i}", "SELECT 1") for i in range(24)]
    run(many, fits_four, out, batch_size=8)
    assert seen == [8, 4, 4, 4, 4, 4, 4]


def test_one_prompt_that_fails_alone_keeps_the_batch_size(
    tmp_path: Path, db: Path
) -> None:
    out = tmp_path / "predictions.jsonl"
    seen: list[int] = []

    def one_is_too_big(prompts: list[str]) -> list[str]:
        seen.append(len(prompts))
        if "question 0" in prompts[0] or any("question 0" in p for p in prompts):
            raise GenerationOutOfMemoryError
        return ["SELECT name FROM singer"] * len(prompts)

    many = [Question(i, "en", db, f"question {i}", "SELECT 1") for i in range(100, 124)]
    many.insert(0, Question(0, "en", db, "question 0", "SELECT 1"))
    run(many, one_is_too_big, out, batch_size=8)
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [r["batch_size"] for r in rows] == [8] * len(many)
    assert seen[-2:] == [8, 1]


def write_dev(root: Path, language: str, items: list[tuple[str, str]]) -> None:
    path = root / f"multispider/with_english_value/dev_{language}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text(
        json.dumps([{"db_id": d, "question": "q", "query": g} for d, g in items]),
        encoding="utf-8",
    )


@pytest.mark.parametrize(
    "other",
    [
        [("d", "SELECT 1"), ("d", "SELECT 2")],
        [("d", "SELECT 1")],
        [("e", "SELECT 1"), ("d", "SELECT 2")],
    ],
)
def test_language_files_that_do_not_line_up_are_refused(
    tmp_path: Path, db: Path, other: list[tuple[str, str]]
) -> None:
    write_dev(tmp_path, "en", [("d", "SELECT 1"), ("d", "SELECT 3")])
    write_dev(tmp_path, "de", other)
    for db_id in ("d", "e"):
        target = tmp_path / f"spider/database/{db_id}/{db_id}.sqlite"
        target.parent.mkdir(parents=True)
        _ = target.write_bytes(db.read_bytes())
    with pytest.raises(ValueError, match="does not line up"):
        _ = load_questions(tmp_path, ("en", "de"))


def test_a_download_has_a_timeout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: list[object] = []

    class Response:
        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        @staticmethod
        def read() -> bytes:
            return b"data"

    def urlopen(_url: str, **kwargs: object) -> Response:
        seen.append(kwargs.get("timeout"))
        return Response()

    monkeypatch.setattr("sqlpilot.pilot.urllib.request.urlopen", urlopen)
    assert fetch("a/b.json", tmp_path).read_bytes() == b"data"
    assert seen
    assert isinstance(seen[0], int | float)


def test_a_run_cut_off_mid_line_resumes_from_the_last_whole_line(
    tmp_path: Path, db: Path
) -> None:
    out = tmp_path / "predictions.jsonl"
    run(questions(db)[:2], lambda p: ["SELECT name FROM singer"] * len(p), out, 2)
    with out.open("a", encoding="utf-8") as file:
        _ = file.write('{"id": 2, "langu')
    seen: list[int] = []

    def finishes(prompts: list[str]) -> list[str]:
        seen.append(len(prompts))
        return ["SELECT name FROM singer"] * len(prompts)

    run(questions(db), finishes, out, batch_size=8)
    assert sum(seen) == 4
    assert len(out.read_text(encoding="utf-8").splitlines()) == 6


def write_file(path: Path, items: list[tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text(
        json.dumps([{"db_id": d, "question": "q", "query": g} for d, g in items]),
        encoding="utf-8",
    )


def test_portuguese_and_local_languages_are_read_beside_multispider_ones(
    tmp_path: Path, db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    items = [("d", "SELECT 1")]
    write_file(tmp_path / "multispider/with_english_value/dev_en.json", items)
    write_file(tmp_path / "multispider/with_english_value/dev_es.json", items)
    write_file(tmp_path / "spider-pt/dev.json", items)
    local = tmp_path / "elsewhere/dev_it.json"
    write_file(local, items)
    target = tmp_path / "spider/database/d/d.sqlite"
    target.parent.mkdir(parents=True)
    _ = target.write_bytes(db.read_bytes())
    monkeypatch.setattr("sqlpilot.pilot.urllib.request.urlopen", pytest.fail)
    loaded = load_questions(tmp_path, ("en", "es", "pt", "it"), {"it": local})
    assert [q.language for q in loaded] == ["en", "es", "pt", "it"]


def test_a_released_jsonl_dev_file_is_read_as_an_extra_language(
    tmp_path: Path, db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    english = tmp_path / "multispider/with_english_value/dev_en.json"
    write_file(english, [("d", "SELECT 1")])
    local = tmp_path / "dev_it.jsonl"
    row = {"id": 0, "db_id": "d", "query": "SELECT 1", "question": "domanda"}
    _ = local.write_text(json.dumps(row) + "\n", encoding="utf-8")
    target = tmp_path / "spider/database/d/d.sqlite"
    target.parent.mkdir(parents=True)
    _ = target.write_bytes(db.read_bytes())
    monkeypatch.setattr("sqlpilot.pilot.urllib.request.urlopen", pytest.fail)
    loaded = load_questions(tmp_path, ("en", "it"), {"it": local})
    assert [q.question for q in loaded if q.language == "it"] == ["domanda"]


def test_the_portuguese_file_comes_from_its_own_dataset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    urls: list[str] = []

    class Response:
        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        @staticmethod
        def read() -> bytes:
            return b"[]"

    def urlopen(url: str, **_kwargs: object) -> Response:
        urls.append(url)
        return Response()

    monkeypatch.setattr("sqlpilot.pilot.urllib.request.urlopen", urlopen)
    _ = dev_file("pt", tmp_path, {})
    assert urls == [PORTUGUESE_URL]
    assert "Marchanjo/spider-pt" in PORTUGUESE_URL


def test_a_local_language_that_does_not_line_up_is_refused(
    tmp_path: Path, db: Path
) -> None:
    write_dev(tmp_path, "en", [("d", "SELECT 1")])
    local = tmp_path / "dev_it.json"
    write_file(local, [("d", "SELECT 2")])
    target = tmp_path / "spider/database/d/d.sqlite"
    target.parent.mkdir(parents=True)
    _ = target.write_bytes(db.read_bytes())
    with pytest.raises(ValueError, match="does not line up"):
        _ = load_questions(tmp_path, ("en", "it"), {"it": local})


class Stored:
    def __init__(self, keys: tuple[str, ...]) -> None:
        super().__init__()
        self._keys = keys

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def keys(self) -> list[str]:
        return list(self._keys)


def fake_modules(
    monkeypatch: pytest.MonkeyPatch,
    adapter_calls: list[str],
    source: list[str],
    saved: tuple[str, ...] = (),
    loaded: tuple[str, ...] = (),
) -> None:
    class Model:
        @staticmethod
        def state_dict() -> dict[str, int]:
            return dict.fromkeys(loaded, 0)

        def to(self, _device: str) -> Model:
            return self

        def eval(self) -> Model:
            return self

        @staticmethod
        def merge_and_unload() -> Model:
            adapter_calls.append("merged")
            return Model()

    def load_model(name: str, **_kwargs: object) -> Model:
        source.append(name)
        return Model()

    def load_tokenizer(*_args: object, **_kwargs: object) -> object:
        return object()

    def load_adapter(_model: Model, name: str) -> Model:
        adapter_calls.append(name)
        return Model()

    def safe_open(_path: str, **_kwargs: object) -> Stored:
        return Stored(saved)

    modules = {
        "torch": types.SimpleNamespace(float16="float16"),
        "transformers": types.SimpleNamespace(
            AutoTokenizer=types.SimpleNamespace(from_pretrained=load_tokenizer),
            AutoModelForImageTextToText=types.SimpleNamespace(
                from_pretrained=load_model
            ),
        ),
        "safetensors": types.SimpleNamespace(safe_open=safe_open),
        "peft": types.SimpleNamespace(
            PeftModel=types.SimpleNamespace(from_pretrained=load_adapter)
        ),
    }
    monkeypatch.setattr("sqlpilot.pilot.importlib.import_module", modules.__getitem__)


def test_an_adapter_directory_is_merged_onto_the_base_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _ = (tmp_path / "adapter_config.json").write_text("{}", encoding="utf-8")
    calls: list[str] = []
    source: list[str] = []
    fake_modules(monkeypatch, calls, source)
    _ = Generator(tmp_path)
    assert source == [MODEL_ID]
    assert calls == [str(tmp_path), "merged"]


def test_a_hub_model_loads_as_a_causal_lm_across_devices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[str, dict[str, object]]] = []

    class Model:
        def eval(self) -> Model:
            return self

    def load_causal(name: str, **kwargs: object) -> Model:
        seen.append((name, kwargs))
        return Model()

    def load_tokenizer(*_args: object, **_kwargs: object) -> object:
        return object()

    modules = {
        "torch": types.SimpleNamespace(float16="float16", bfloat16="bfloat16"),
        "transformers": types.SimpleNamespace(
            AutoTokenizer=types.SimpleNamespace(from_pretrained=load_tokenizer),
            AutoModelForCausalLM=types.SimpleNamespace(from_pretrained=load_causal),
        ),
    }
    monkeypatch.setattr("sqlpilot.pilot.importlib.import_module", modules.__getitem__)
    _ = Generator(hub_model="org/some-7B")
    assert seen == [("org/some-7B", {"dtype": "float16", "device_map": "auto"})]
    seen.clear()
    _ = Generator(hub_model="org/some-7B", dtype="bfloat16")
    assert seen[0][1]["dtype"] == "bfloat16"


def test_a_hub_model_names_the_predictions_file_and_excludes_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, db: Path
) -> None:
    write_dev(tmp_path / "data", "en", [("d", "SELECT 1")])
    target = tmp_path / "data/spider/database/d/d.sqlite"
    target.parent.mkdir(parents=True)
    _ = target.write_bytes(db.read_bytes())
    hubs: list[str | None] = []

    def fake_generator(
        _model: Path | None,
        *,
        single_turn: bool,
        hub_model: str | None,
        dtype: str,
        prompt_version: str,
    ) -> Callable[[list[str]], list[str]]:
        assert dtype == "float16"
        assert prompt_version == "v2"
        assert not single_turn
        hubs.append(hub_model)
        return lambda prompts: ["SELECT 1"] * len(prompts)

    monkeypatch.setattr("sqlpilot.pilot.Generator", fake_generator)
    common = ["--data", str(tmp_path / "data"), "--languages", "en"]
    main([*common, "--output", str(tmp_path / "out"), "--hub-model", "org/Some-7B"])
    assert hubs == ["org/Some-7B"]
    assert (tmp_path / "out/predictions-org--Some-7B.jsonl").exists()
    with pytest.raises(SystemExit):
        main([*common, "--model", str(tmp_path), "--hub-model", "org/Some-7B"])


@pytest.mark.parametrize("empty", ["", "  "])
def test_an_empty_hub_model_is_refused(
    empty: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        main(["--hub-model", empty])
    assert "cannot be empty" in capsys.readouterr().err


def adapter_dir(path: Path, base: str = MODEL_ID) -> None:
    _ = (path / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": base}), encoding="utf-8"
    )
    _ = (path / "adapter_model.safetensors").write_bytes(b"")


def test_an_adapter_whose_weights_match_nothing_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    adapter_dir(tmp_path)
    key = "base_model.model.model.layers.0.q.lora_A.weight"
    fake_modules(monkeypatch, [], [], (key,), ("other.lora_A.default.weight",))
    with pytest.raises(ValueError, match="match no base weight"):
        _ = Generator(tmp_path)


def test_an_adapter_whose_weights_all_load_is_merged(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    adapter_dir(tmp_path)
    key = "base_model.model.model.layers.0.q.lora_A.weight"
    calls: list[str] = []
    fake_modules(
        monkeypatch,
        calls,
        [],
        (key,),
        ("base_model.model.model.layers.0.q.lora_A.default.weight",),
    )
    _ = Generator(tmp_path)
    assert calls[-1] == "merged"


def test_an_adapter_for_another_base_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    adapter_dir(tmp_path, "other/base")
    fake_modules(monkeypatch, [], [])
    with pytest.raises(ValueError, match="not Qwen"):
        _ = Generator(tmp_path)


def test_a_missing_model_or_malformed_extra_fails_before_any_download(
    tmp_path: Path,
) -> None:
    with pytest.raises(FileNotFoundError, match="does not exist"):
        main(["--model", str(tmp_path / "nope"), "--data", str(tmp_path / "d")])
    with pytest.raises(ValueError, match="LANG=FILE"):
        main(["--extra", "/some/dev_it.json", "--data", str(tmp_path / "d")])
    assert not (tmp_path / "d").exists()


def test_an_empty_extra_path_is_refused() -> None:
    with pytest.raises(ValueError, match="LANG=FILE"):
        check_paths(None, None, ["it="])


def test_the_listing_of_a_missing_path_goes_three_levels_deep(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "datasets/owner/slug").mkdir(parents=True)
    real = Path

    def fake_path(*parts: str) -> Path:
        return tmp_path if parts == ("/kaggle/input",) else real(*parts)

    monkeypatch.setattr("sqlpilot.pilot.Path", fake_path)
    with pytest.raises(FileNotFoundError, match="slug"):
        check_paths(tmp_path / "nope", None, [])


def test_a_local_path_of_the_same_base_is_accepted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    adapter_dir(tmp_path, "/kaggle/input/models/qwen/Qwen3.5-4B/")
    fake_modules(monkeypatch, [], [])
    _ = Generator(tmp_path)


def test_extra_saved_tensors_do_not_refuse_an_adapter(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    adapter_dir(tmp_path)
    saved = (
        "m.q.lora_A.weight",
        "m.q.lora_magnitude_vector",
        "m.embed.lora_embedding_A",
    )
    fake_modules(monkeypatch, [], [], saved, ("m.q.lora_A.default.weight",))
    _ = Generator(tmp_path)


def test_a_full_model_directory_is_loaded_as_it_is(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _ = (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    calls: list[str] = []
    source: list[str] = []
    fake_modules(monkeypatch, calls, source)
    _ = Generator(tmp_path)
    assert source == [str(tmp_path)]
    assert not calls


def test_the_output_file_names_the_model_and_resumes_from_a_partial_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, db: Path
) -> None:
    write_dev(tmp_path / "data", "en", [("d", "SELECT 1")])
    target = tmp_path / "data/spider/database/d/d.sqlite"
    target.parent.mkdir(parents=True)
    _ = target.write_bytes(db.read_bytes())
    started: list[Path | None] = []
    turns: list[bool] = []
    (tmp_path / "tuned-a").mkdir()
    (tmp_path / "tuned-b").mkdir()
    (tmp_path / "other").mkdir()

    def fake_generator(
        model: Path | None,
        *,
        single_turn: bool,
        hub_model: str | None,
        dtype: str,
        prompt_version: str,
    ) -> Callable[[list[str]], list[str]]:
        assert dtype == "float16"
        assert prompt_version == "v2"
        assert hub_model is None
        started.append(model)
        turns.append(single_turn)

        def generate(prompts: list[str]) -> list[str]:
            return ["SELECT 1"] * len(prompts)

        return generate

    monkeypatch.setattr("sqlpilot.pilot.Generator", fake_generator)
    common = ["--data", str(tmp_path / "data"), "--output", str(tmp_path / "out")]
    main([*common, "--languages", "en", "--model", str(tmp_path / "tuned-a")])
    assert (tmp_path / "out/predictions-tuned-a.jsonl").exists()
    assert started == [tmp_path / "tuned-a"]
    main([*common, "--languages", "en", "--single-turn"])
    assert (tmp_path / "out/predictions-base.jsonl").exists()
    assert turns == [False, True]

    partial = tmp_path / "in/predictions-tuned-b.jsonl"
    partial.parent.mkdir()
    row = {"id": 0, "language": "en", "prediction": "x", "gold": "g", "correct": False}
    _ = partial.write_text(json.dumps(row) + "\n", encoding="utf-8")
    args = [
        *common,
        "--languages",
        "en",
        "--model",
        str(tmp_path / "tuned-b"),
        "--resume",
        str(partial),
    ]
    main(args)
    kept = (tmp_path / "out/predictions-tuned-b.jsonl").read_text(encoding="utf-8")
    assert kept.splitlines() == [json.dumps(row)]
    with pytest.raises(ValueError, match="is not the predictions file"):
        main([
            *common,
            "--languages",
            "en",
            "--model",
            str(tmp_path / "other"),
            "--resume",
            str(partial),
        ])


def test_main_applies_limit_and_refuses_below_one(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, db: Path
) -> None:
    write_dev(tmp_path / "data", "en", [("d", f"SELECT {i}") for i in range(30)])
    target = tmp_path / "data/spider/database/d/d.sqlite"
    target.parent.mkdir(parents=True)
    _ = target.write_bytes(db.read_bytes())

    def fake_generator(
        model: Path | None,
        *,
        single_turn: bool,
        hub_model: str | None,
        dtype: str,
        prompt_version: str,
    ) -> Callable[[list[str]], list[str]]:
        assert dtype == "float16"
        assert prompt_version == "v2"
        assert (model, single_turn, hub_model) == (None, False, None)
        return lambda prompts: ["SELECT 1"] * len(prompts)

    monkeypatch.setattr("sqlpilot.pilot.Generator", fake_generator)
    common = ["--data", str(tmp_path / "data"), "--languages", "en"]
    main([*common, "--output", str(tmp_path / "out"), "--limit", "4"])
    written = (tmp_path / "out/predictions-base.jsonl").read_text("utf-8")
    assert len(written.splitlines()) == 4
    for bad in ("0", "-1"):
        with pytest.raises(SystemExit):
            main([*common, "--output", str(tmp_path / "none"), "--limit", bad])
    assert not (tmp_path / "none").exists()


def test_limit_keeps_the_same_seeded_indices_in_every_language(db: Path) -> None:
    many = [
        Question(i, language, db, f"question {i}", "SELECT name FROM singer")
        for language in ("en", "de", "fr")
        for i in range(200)
    ]
    kept = limit_questions(many, 20)
    by_language = {
        language: [q.id for q in kept if q.language == language]
        for language in ("en", "de", "fr")
    }
    assert by_language["en"] == by_language["de"] == by_language["fr"]
    assert len(by_language["en"]) == 20
    assert by_language["en"] != list(range(20))
    assert limit_questions(many, 20) == kept
    assert limit_questions(many, 500) == many


def write_bird(root: Path, db: Path) -> Path:
    folder = root / "bird" / "dev_databases" / "dev_databases" / "shop"
    folder.mkdir(parents=True)
    _ = (folder / "shop.sqlite").write_bytes(db.read_bytes())
    items = [
        {"question_id": i, "db_id": "shop", "question": f"question {i}",
         "evidence": f"hint {i}" if i else "", "SQL": "SELECT name FROM singer"}
        for i in range(2)
    ]  # fmt: skip
    _ = (root / "bird" / "dev.json").write_text(json.dumps(items), encoding="utf-8")
    return root / "bird"


def test_bird_questions_find_their_database_under_the_mount_and_carry_evidence(
    tmp_path: Path, db: Path
) -> None:
    loaded = load_bird(write_bird(tmp_path, db))
    assert [(q.language, q.id, q.evidence) for q in loaded] == [
        ("bird", 0, ""),
        ("bird", 1, "hint 1"),
    ]
    assert loaded[0].db_path.name == "shop.sqlite"
    assert "Hint: hint 1\n" in build_prompt("s", "q", "hint 1")
    assert "Hint: None\n" in build_prompt("s", "q")


def test_a_bird_run_hints_with_evidence_and_scores_by_row_set(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, db: Path
) -> None:
    seen: list[str] = []

    def generate(prompts: list[str]) -> list[str]:
        seen.extend(prompts)
        return [
            "```sql\nSELECT DISTINCT name FROM singer ORDER BY name DESC\n```"
        ] * len(prompts)

    def fake_generator(
        model: Path | None,
        *,
        single_turn: bool,
        hub_model: str | None,
        dtype: str,
        prompt_version: str,
    ) -> Callable[[list[str]], list[str]]:
        assert dtype == "float16"
        assert prompt_version == "v2"
        assert (model, single_turn, hub_model) == (None, False, None)
        return generate

    monkeypatch.setattr("sqlpilot.pilot.Generator", fake_generator)
    out = tmp_path / "out"
    main(["--bird", str(write_bird(tmp_path, db)), "--output", str(out)])
    rows = [
        json.loads(line)
        for line in (out / "predictions-base.jsonl").read_text("utf-8").splitlines()
    ]
    assert [(r["language"], r["correct"]) for r in rows] == [("bird", True)] * 2
    assert any("Hint: hint 1\n" in p for p in seen)
    with pytest.raises(FileNotFoundError):
        main(["--bird", str(tmp_path / "missing"), "--output", str(out)])


def test_a_bird_run_with_bare_sql_takes_a_bare_answer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, db: Path
) -> None:
    def fake_generator(
        model: Path | None,
        *,
        single_turn: bool,
        hub_model: str | None,
        dtype: str,
        prompt_version: str,
    ) -> Callable[[list[str]], list[str]]:
        assert dtype == "float16"
        assert prompt_version == "v2"
        assert (model, single_turn, hub_model) == (None, False, None)
        return lambda prompts: ["SELECT name FROM singer"] * len(prompts)

    monkeypatch.setattr("sqlpilot.pilot.Generator", fake_generator)
    out = tmp_path / "out"
    bird = str(write_bird(tmp_path, db))
    main(["--bird", bird, "--bare-sql", "--output", str(out)])
    rows = [
        json.loads(line)
        for line in (out / "predictions-base.jsonl").read_text("utf-8").splitlines()
    ]
    assert [(r["prediction"], r["correct"]) for r in rows] == [
        ("SELECT name FROM singer", True)
    ] * 2


def fake_voting_generator(
    monkeypatch: pytest.MonkeyPatch, seen: dict[str, object]
) -> None:
    good = "```sql\nSELECT name FROM singer\n```"
    bad = "```sql\nSELECT name FROM nowhere\n```"

    class Voting:
        def __call__(self, _prompts: list[str]) -> list[str]:
            raise AssertionError

        @staticmethod
        def sample(
            prompts: list[str], *, samples: int, temperature: float, top_p: float
        ) -> list[list[str]]:
            seen.update(samples=samples, temperature=temperature, top_p=top_p)
            return [[bad, good, good][:samples]] * len(prompts)

    def make(*_args: object, **_kwargs: object) -> Voting:
        return Voting()

    monkeypatch.setattr("sqlpilot.pilot.Generator", make)


def test_a_vote_run_keeps_the_majority_and_writes_every_candidate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, db: Path
) -> None:
    seen: dict[str, object] = {}
    fake_voting_generator(monkeypatch, seen)
    out = tmp_path / "out"
    bird = str(write_bird(tmp_path, db))
    main(["--bird", bird, "--vote", "3", "--top-p", "0.9", "--output", str(out)])
    assert seen == {"samples": 3, "temperature": 0.8, "top_p": 0.9}
    rows = [
        json.loads(line)
        for line in (out / "predictions-base.jsonl").read_text("utf-8").splitlines()
    ]
    assert [(r["prediction"], r["correct"]) for r in rows] == [
        ("SELECT name FROM singer", True)
    ] * 2
    audit = [
        json.loads(line)
        for line in (out / "candidates-base.jsonl").read_text("utf-8").splitlines()
    ]
    assert [(a["id"], a["chosen"], len(a["candidates"])) for a in audit] == [
        (0, 1, 3),
        (1, 1, 3),
    ]
    assert audit[0]["candidates"][0] == "SELECT name FROM nowhere"


def test_a_vote_run_refuses_a_greedy_predictions_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, db: Path
) -> None:
    out = tmp_path / "out"
    out.mkdir()
    greedy = {"id": 0, "language": "bird", "dtype": "float16"}
    _ = (out / "predictions-base.jsonl").write_text(
        json.dumps(greedy) + "\n", encoding="utf-8"
    )
    fake_voting_generator(monkeypatch, {})
    bird = str(write_bird(tmp_path, db))
    with pytest.raises(ValueError, match="vote"):
        main(["--bird", bird, "--vote", "3", "--output", str(out)])


def test_a_greedy_run_refuses_a_vote_predictions_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, db: Path
) -> None:
    out = tmp_path / "out"
    fake_voting_generator(monkeypatch, {})
    bird = str(write_bird(tmp_path, db))
    main(["--bird", bird, "--vote", "3", "--output", str(out)])
    rows = (out / "predictions-base.jsonl").read_text("utf-8").splitlines()
    assert json.loads(rows[0])["vote"] == "3@0.8/0.95"
    with pytest.raises(ValueError, match="vote"):
        main(["--bird", bird, "--output", str(out)])


def test_a_greedy_run_writes_no_candidates_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, db: Path
) -> None:
    def greedy(prompts: list[str]) -> list[str]:
        return ["SELECT name FROM singer"] * len(prompts)

    def make(*_args: object, **_kwargs: object) -> Callable[[list[str]], list[str]]:
        return greedy

    monkeypatch.setattr("sqlpilot.pilot.Generator", make)
    out = tmp_path / "out"
    main(["--bird", str(write_bird(tmp_path, db)), "--bare-sql", "--output", str(out)])
    assert not (out / "candidates-base.jsonl").exists()


def test_a_vote_needs_bird_and_a_temperature_above_zero(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, db: Path
) -> None:
    fake_voting_generator(monkeypatch, {})
    bird = str(write_bird(tmp_path, db))
    out = str(tmp_path / "out")
    for argv in (
        ["--vote", "3", "--output", out],
        ["--bird", bird, "--vote", "0", "--output", out],
        ["--bird", bird, "--vote", "2", "--temperature", "0", "--output", out],
    ):
        with pytest.raises(SystemExit):
            main(argv)
    main(["--bird", bird, "--vote", "1", "--temperature", "0", "--output", out])


def test_sampling_asks_for_n_sequences_and_groups_them_per_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[dict[str, object]] = []
    seeds: list[int] = []

    def fake_generate(
        _self: Generator, prompts: list[str], **options: object
    ) -> list[str]:
        seen.append(options)
        return [f"{p}{k}" for p in prompts for k in range(2)]

    monkeypatch.setattr(Generator, "_generate", fake_generate)
    generator = Generator.__new__(Generator)
    monkeypatch.setattr(generator, "_seeded", False, raising=False)
    monkeypatch.setattr(
        generator,
        "_torch",
        types.SimpleNamespace(manual_seed=seeds.append),
        raising=False,
    )
    got = generator.sample(["a", "b"], samples=2, temperature=0.7, top_p=0.9)
    assert got == [["a0", "a1"], ["b0", "b1"]]
    assert seen[0]["do_sample"] is True
    assert seen[0]["num_return_sequences"] == 2
    assert seen[0]["temperature"] == pytest.approx(0.7)
    assert seen[0]["top_p"] == pytest.approx(0.9)
    _ = generator.sample(["a"], samples=2, temperature=0, top_p=0.9)
    assert seen[1]["do_sample"] is False
    assert "temperature" not in seen[1]
    assert len(seeds) == 1
