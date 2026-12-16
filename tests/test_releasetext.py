"""The repository README and the submission draft."""

import json
from typing import TYPE_CHECKING, Any

import pytest

from sqlpilot.adaption import load_stages
from sqlpilot.releasetext import main, readme, submission
from sqlpilot.scores import Scores, collect

if TYPE_CHECKING:
    from pathlib import Path

EASY = {
    "select": [False, [[0, [0, 1, False], None]]],
    "from": {"table_units": [["table_unit", 0]], "conds": []},
    "where": [],
    "groupBy": [],
    "having": [],
    "orderBy": [],
    "limit": None,
    "intersect": None,
    "except": None,
    "union": None,
}
LABELS = ["easy", "medium", "hard", "extra"] * 5


def _rows(language: str, every: int, count: int = 20) -> list[Any]:
    return [
        {
            "id": i,
            "language": language,
            "prediction": "",
            "gold": "",
            "correct": i % every == 0,
            "seconds": 1.0,
        }
        for i in range(count)
    ]


def _scores(tuned_every: int = 2) -> Scores:
    bird = {
        "Qwen3.5-4B": _rows("bird", 4, 100),
        "SQLinguist-4B": _rows("bird", tuned_every, 100),
    }
    return collect(
        [*_rows("en", 4), *_rows("de", 4)],
        [*_rows("en", 2), *_rows("de", 2)],
        LABELS,
        bird,
    )


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    _ = path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _training(folder: Path) -> dict[str, Any]:
    _write(folder / "job.jsonl", [{"row_id": 0}])
    _write(folder / "translated.jsonl", [{"target_language_code": "de"}])
    _write(folder / "joined.jsonl", [{"language": "de"}])
    _write(folder / "picked.jsonl", [{"db_id": "a"}])
    return {
        "rows": 1234,
        "rank": 16,
        "epochs": 1,
        "steps": 100,
        "adaptive_data": [
            {
                "source": "Spider",
                "job": "job.jsonl",
                "translated": "translated.jsonl",
                "joined": "joined.jsonl",
                "picked": "picked.jsonl",
            }
        ],
    }


def test_the_readme_links_the_chart_and_the_command_reference() -> None:
    text = readme(_scores())
    assert "(docs/accuracy.png)" in text
    assert "(docs/commands.md)" in text
    assert "| Model | Size | BIRD dev | Source |" in text
    assert "X:\\" not in text


def test_the_submission_title_drops_near_gpt4o_when_the_gap_is_wide(
    tmp_path: Path,
) -> None:
    training = _training(tmp_path)
    stages = load_stages(training, tmp_path)
    text = submission(_scores(), stages, training)
    assert "near GPT-4o" not in text
    assert "a 4B text-to-SQL model on BIRD, in 10 languages" in text


def test_the_submission_without_bird_scores_is_refused(tmp_path: Path) -> None:
    training = _training(tmp_path)
    scores = collect(_rows("en", 4), _rows("en", 2), LABELS, {})
    with pytest.raises(ValueError, match="BIRD dev"):
        _ = submission(scores, load_stages(training, tmp_path), training)


def test_the_submission_carries_the_table_and_the_caution(tmp_path: Path) -> None:
    training = _training(tmp_path)
    text = submission(_scores(), load_stages(training, tmp_path), training)
    assert "**What to keep in mind.**" in text
    assert "| Model | Size | BIRD dev | Source |" in text
    assert "Our two rows are from our harness." in text


def test_the_command_writes_both_files(tmp_path: Path) -> None:
    _write(tmp_path / "base.jsonl", _rows("en", 4))
    _write(tmp_path / "tuned.jsonl", _rows("en", 2))
    _write(tmp_path / "bird_base.jsonl", _rows("bird", 4, 40))
    _write(tmp_path / "bird_tuned.jsonl", _rows("bird", 2, 40))
    _ = (tmp_path / "dev.json").write_text(
        json.dumps([{"sql": EASY}] * 20),
        encoding="utf-8",
    )
    training = _training(tmp_path)
    _ = (tmp_path / "training.json").write_text(json.dumps(training), encoding="utf-8")
    main([
        str(tmp_path / "base.jsonl"),
        str(tmp_path / "tuned.jsonl"),
        "--dev-json",
        str(tmp_path / "dev.json"),
        "--training",
        str(tmp_path / "training.json"),
        "--readme",
        str(tmp_path / "README.md"),
        "--submission",
        str(tmp_path / "submission.md"),
        "--bird",
        f"Qwen3.5-4B={tmp_path / 'bird_base.jsonl'}",
        "--bird",
        f"SQLinguist-4B={tmp_path / 'bird_tuned.jsonl'}",
    ])
    assert (
        (tmp_path / "README.md").read_text(encoding="utf-8").startswith("# SQLinguist")
    )
    assert "## Title" in (tmp_path / "submission.md").read_text(encoding="utf-8")
