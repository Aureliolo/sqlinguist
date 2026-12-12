"""Per-language accuracy, intervals, gaps and timing from a predictions file."""

import json
from typing import TYPE_CHECKING

from sqlpilot.summary import load, main, summarise

if TYPE_CHECKING:
    from pathlib import Path

    import pytest

    from sqlpilot.summary import Prediction


def record(
    question_id: int, language: str, *, correct: bool, seconds: float = 1.0
) -> Prediction:
    return {
        "id": question_id,
        "language": language,
        "prediction": "SELECT 1",
        "gold": "SELECT 1",
        "correct": correct,
        "seconds": seconds,
    }


def records() -> list[Prediction]:
    english = [record(i, "en", correct=True, seconds=1.0) for i in range(40)]
    german = [record(i, "de", correct=i % 2 == 0, seconds=2.0 + i) for i in range(40)]
    return english + german


def test_accuracy_gap_and_median_seconds_per_language() -> None:
    rows = {row.language: row for row in summarise(records())}
    assert rows["en"].accuracy == 1.0
    assert rows["de"].accuracy == 0.5
    assert rows["de"].gap == -0.5
    assert rows["en"].median_seconds == 1.0
    assert rows["de"].median_seconds == 21.5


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
    path.write_text(
        "".join(json.dumps(r) + "\n" for r in records()[:3]), encoding="utf-8"
    )
    assert load(path) == records()[:3]


def test_main_prints_a_table(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "predictions.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records()), encoding="utf-8")
    main([str(path)])
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].split()[:3] == ["language", "questions", "accuracy"]
    assert [line.split()[0] for line in lines[1:]] == ["en", "de"]
    assert "50.0%" in lines[2]
