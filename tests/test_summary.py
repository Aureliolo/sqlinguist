"""Per-language accuracy, intervals, gaps and timing from a predictions file."""

import json
from typing import TYPE_CHECKING, Any

import pytest

from sqlpilot.summary import (
    by_hardness,
    clustered_interval,
    compare,
    load,
    load_hardness,
    main,
    mcnemar,
    paired_interval,
    pooled,
    shared,
    summarise,
)

if TYPE_CHECKING:
    from pathlib import Path

    from sqlpilot.summary import Prediction


def record(
    question_id: int,
    language: str,
    *,
    correct: bool,
    seconds: float = 1.0,
    error: str | None = None,
) -> Prediction:
    row: Prediction = {
        "id": question_id,
        "language": language,
        "prediction": "SELECT 1",
        "gold": "SELECT 1",
        "correct": correct,
        "seconds": seconds,
    }
    if error is not None:
        row["error"] = error
    return row


def records() -> list[Prediction]:
    english = [record(i, "en", correct=True, seconds=1.0) for i in range(40)]
    german = [record(i, "de", correct=i % 2 == 0, seconds=2.0 + i) for i in range(40)]
    return english + german


def test_accuracy_gap_and_median_seconds_per_language() -> None:
    rows = {row.language: row for row in summarise(records())}
    assert rows["en"].accuracy == pytest.approx(1.0)
    assert rows["de"].accuracy == pytest.approx(0.5)
    assert rows["de"].gap == pytest.approx(-0.5)
    assert rows["en"].median_seconds == pytest.approx(1.0)
    assert rows["de"].median_seconds == pytest.approx(21.5)


def test_intervals_surround_the_estimate_and_are_paired_with_english() -> None:
    rows = {row.language: row for row in summarise(records())}
    assert rows["en"].interval == (1.0, 1.0)
    assert rows["en"].gap_interval == (0.0, 0.0)
    low, high = rows["de"].interval
    assert low < 0.5 < high
    gap_low, gap_high = rows["de"].gap_interval
    assert gap_low < -0.5 < gap_high
    assert gap_high < 0


def test_the_same_seed_gives_the_same_intervals() -> None:
    assert summarise(records()) == summarise(records())


def test_only_questions_answered_in_every_language_are_compared() -> None:
    extra = [record(99, "en", correct=False)]
    rows = {row.language: row for row in summarise(records() + extra)}
    assert rows["en"].questions == 40


def test_load_reads_one_json_object_per_line(tmp_path: Path) -> None:
    path = tmp_path / "predictions.jsonl"
    _ = path.write_text(
        "".join(json.dumps(r) + "\n" for r in records()[:3]), encoding="utf-8"
    )
    assert load(path) == records()[:3]


def test_main_prints_a_table(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "predictions.jsonl"
    _ = path.write_text(
        "".join(json.dumps(r) + "\n" for r in records()), encoding="utf-8"
    )
    main([str(path)])
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("Metric: execution accuracy")
    assert lines[1].split()[:3] == ["language", "questions", "accuracy"]
    assert [line.split()[0] for line in lines[2:]] == ["en", "de"]
    assert "50.0%" in lines[3]


def test_mcnemar_counts_discordant_pairs_and_gives_the_exact_p_value() -> None:
    first = [record(i, "en", correct=True) for i in range(10)]
    second = [record(i, "en", correct=i >= 8) for i in range(10)]
    (result,) = mcnemar(first, second)
    assert (result.only_first, result.only_second) == (8, 0)
    assert result.p_value == pytest.approx(2 / 256)
    (tie,) = mcnemar(first, first)
    assert tie.p_value == pytest.approx(1.0)


def test_out_of_memory_rows_are_counted_per_language(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = [record(i, "en", correct=True) for i in range(10)]
    rows += [
        record(i, "de", correct=i >= 3, error="oom" if i < 3 else None)
        for i in range(10)
    ]
    summary = {row.language: row for row in summarise(rows)}
    assert summary["en"].out_of_memory == 0
    assert summary["de"].out_of_memory == 3
    path = tmp_path / "predictions.jsonl"
    _ = path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    main([str(path)])
    lines = capsys.readouterr().out.splitlines()
    assert lines[1].endswith("out of memory")
    assert lines[2].split()[-1] == "0"
    assert lines[3].split()[-1] == "3"


def test_median_seconds_cover_the_same_questions_as_accuracy() -> None:
    slow = [record(i, "en", correct=False, seconds=1000.0) for i in range(100, 150)]
    rows = [*records(), *slow]
    summary = {row.language: row for row in summarise(rows)}
    assert summary["en"].median_seconds == pytest.approx(1.0)


def test_compare_gives_the_paired_difference_with_its_interval_and_p() -> None:
    base = [record(i, "en", correct=i < 20) for i in range(40)]
    tuned = [record(i, "en", correct=i < 30) for i in range(40)]
    (result,) = compare(base, tuned)
    assert result.difference == pytest.approx(0.25)
    assert result.interval[0] < 0.25 < result.interval[1]
    assert result.interval[0] > 0
    assert (result.test.only_first, result.test.only_second) == (0, 10)
    assert result.test.p_value == pytest.approx(2 / 1024)


def test_main_compare_prints_one_line_per_language(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    paths = [tmp_path / "base.jsonl", tmp_path / "tuned.jsonl"]
    for path, rows in zip(paths, (records(), records()[:40]), strict=True):
        _ = path.write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")
    main(["--compare", *map(str, paths)])
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[0] for line in lines[2:]] == ["en"]
    assert lines[2].endswith("0.0000") is False
    assert lines[2].split()[-1] == "1.0000"
    with pytest.raises(SystemExit):
        main([])


def parsed(
    *,
    columns: int = 1,
    where: bool = False,
    group: bool = False,
    order: bool = False,
    limit: bool = False,
) -> dict[str, Any]:
    column = [0, [0, 1, False], None]
    return {
        "select": [False, [column] * columns],
        "from": {"table_units": [["table_unit", 0]], "conds": []},
        "where": [[False, 2, column, 1, None]] if where else [],
        "groupBy": [[0, 1, False]] if group else [],
        "having": [],
        "orderBy": ["asc", [column]] if order else [],
        "limit": 3 if limit else None,
        "intersect": None,
        "except": None,
        "union": None,
    }


LABELLED = [
    parsed(),
    parsed(columns=2, where=True),
    parsed(where=True, group=True, order=True),
    parsed(where=True, group=True, order=True, limit=True),
]


def test_hardness_labels_come_from_the_parsed_sql_of_a_dev_file(tmp_path: Path) -> None:
    path = tmp_path / "dev.json"
    _ = path.write_text(json.dumps([{"sql": s} for s in LABELLED]), encoding="utf-8")
    assert load_hardness(path) == ["easy", "medium", "hard", "extra"]


def test_by_hardness_pairs_questions_by_index_within_a_language() -> None:
    labels = ["easy", "easy", "hard", "hard"]
    base = [record(i, "en", correct=i == 0) for i in range(4)]
    tuned = [record(i, "en", correct=i != 3) for i in range(4)]
    rows = by_hardness(base, tuned, labels)
    assert [(r.language, r.hardness, r.questions) for r in rows] == [
        ("en", "easy", 2),
        ("en", "hard", 2),
    ]
    assert (rows[0].first_accuracy, rows[0].second_accuracy) == (0.5, 1.0)
    assert (rows[1].first_accuracy, rows[1].second_accuracy) == (0.0, 0.5)
    with pytest.raises(ValueError, match="no label"):
        _ = by_hardness(base, tuned, labels[:2])


def test_by_hardness_carries_a_paired_interval_of_the_difference() -> None:
    labels = ["easy"] * 20
    base = [record(i, "en", correct=False) for i in range(20)]
    tuned = [record(i, "en", correct=True) for i in range(20)]
    [row] = by_hardness(base, tuned, labels)
    assert row.interval == (1.0, 1.0)
    mixed = [record(i, "en", correct=i % 2 == 0) for i in range(20)]
    [noisy] = by_hardness(base, mixed, labels)
    assert noisy.interval[0] < 0.5 < noisy.interval[1]


def test_pooled_hardness_counts_every_language_once_per_level() -> None:
    labels = ["easy", "hard"]
    base = [record(i, x, correct=False) for x in ("en", "de") for i in range(2)]
    tuned = [record(i, x, correct=x == "en") for x in ("en", "de") for i in range(2)]
    rows = by_hardness(base, tuned, labels, pooled=True)
    assert [(r.language, r.hardness, r.questions) for r in rows] == [
        ("all", "easy", 2),
        ("all", "hard", 2),
    ]
    assert (rows[0].first_accuracy, rows[0].second_accuracy) == (0.0, 0.5)


def test_pooled_hardness_interval_resamples_question_ids_across_languages() -> None:
    languages = ["en", "de", "fr", "es", "it"]
    labels = ["easy"] * 100
    base = [record(i, x, correct=False) for x in languages for i in range(100)]
    tuned = [record(i, x, correct=i % 2 == 0) for x in languages for i in range(100)]
    (row,) = by_hardness(base, tuned, labels, pooled=True)
    ids = [i for _ in languages for i in range(100)]
    first = [False] * 500
    second = [i % 2 == 0 for i in ids]
    assert row.interval == clustered_interval(ids, first, second)
    independent = paired_interval(first, second)
    assert independent[1] - independent[0] < row.interval[1] - row.interval[0]


def test_pooled_difference_covers_every_language_with_a_clustered_interval() -> None:
    languages = ["en", "de", "fr"]
    base = [record(i, x, correct=i < 10) for x in languages for i in range(20)]
    tuned = [record(i, x, correct=i < 15) for x in languages for i in range(20)]
    found = pooled(base, tuned)
    assert (found.questions, found.first_accuracy, found.second_accuracy) == (
        60,
        0.5,
        0.75,
    )
    assert (found.test.only_first, found.test.only_second) == (0, 15)
    ids = [i for _ in languages for i in range(20)]
    expected = clustered_interval(ids, [i < 10 for i in ids], [i < 15 for i in ids])
    assert found.interval == expected


def test_clustered_interval_keeps_a_questions_languages_together() -> None:
    ids = [i for i in range(100) for _ in range(5)]
    a = [False] * 500
    b = [i % 2 == 0 for i in ids]
    low, high = clustered_interval(ids, a, b)
    assert low < 0.5 < high
    assert high - low > 0.15
    independent = paired_interval(a, b)
    assert independent[1] - independent[0] < high - low


def test_paired_interval_is_narrow_when_the_two_runs_move_together() -> None:
    a = [i % 2 == 0 for i in range(200)]
    b = [x or i % 20 == 1 for i, x in enumerate(a)]
    low, high = paired_interval(a, b)
    assert low < 0.05 < high
    assert high - low < 0.1


def test_shared_keeps_only_pairs_in_both_files() -> None:
    first = [record(i, "en", correct=True) for i in range(5)]
    second = [record(i, "en", correct=True) for i in range(2)]
    assert shared(first, second) == (first[:2], second)


def test_main_compare_by_hardness_prints_the_table(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dev_json = tmp_path / "dev.json"
    _ = dev_json.write_text(json.dumps([{"sql": s} for s in LABELLED]), "utf-8")
    paths = [tmp_path / "base.jsonl", tmp_path / "tuned.jsonl"]
    for path, correct in zip(paths, ([False] * 4, [True] * 4), strict=True):
        rows = [record(i, "en", correct=c) for i, c in enumerate(correct)]
        _ = path.write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")
    main(["--compare", *map(str, paths), "--by-hardness", str(dev_json)])
    lines = capsys.readouterr().out.splitlines()
    header = (
        "language  hardness  questions  base  tuned  difference (points)  95% interval"
    )
    table = lines[lines.index(header) + 1 :]
    assert table == [
        "en  easy  1  0.0%  100.0%  +100.0  [+100.0, +100.0]",
        "en  medium  1  0.0%  100.0%  +100.0  [+100.0, +100.0]",
        "en  hard  1  0.0%  100.0%  +100.0  [+100.0, +100.0]",
        "en  extra  1  0.0%  100.0%  +100.0  [+100.0, +100.0]",
    ]
    with pytest.raises(SystemExit):
        main([str(paths[0]), "--by-hardness", str(dev_json)])
