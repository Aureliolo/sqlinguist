"""What Adaption's tools did, counted from the build files."""

import json
from typing import TYPE_CHECKING, Any

from sqlpilot.adaption import load_stages, section, sentence

if TYPE_CHECKING:
    from pathlib import Path


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    _ = path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _training(folder: Path) -> dict[str, Any]:
    _write(folder / "job.jsonl", [{"row_id": i, "prompt": "q"} for i in range(3)])
    _write(
        folder / "translated.jsonl",
        [
            {"target_language_code": "original"},
            {"target_language_code": "de"},
            {"target_language_code": "de"},
            {"target_language_code": "de"},
            {"target_language_code": "zh-Hans"},
            {"target_language_code": "zh-Hans"},
        ],
    )
    _write(
        folder / "joined.jsonl",
        [{"language": "de"}, {"language": "de"}, {"language": "zh"}],
    )
    _write(folder / "picked.jsonl", [{"db_id": "a"}, {"db_id": "a"}, {"db_id": "b"}])
    return {
        "rows": 1234,
        "rank": 16,
        "alpha": 32,
        "epochs": 1,
        "learning_rate": 0.0003,
        "adaptive_data": [
            {
                "source": "BIRD",
                "job": "job.jsonl",
                "translated": "translated.jsonl",
                "joined": "joined.jsonl",
                "picked": "picked.jsonl",
            }
        ],
    }


def test_counts_come_from_the_files_and_the_original_is_left_out(
    tmp_path: Path,
) -> None:
    (stage,) = load_stages(_training(tmp_path), tmp_path)
    assert stage.source == "BIRD"
    assert stage.sent == 3
    assert dict(stage.returned) == {"de": 3, "zh": 2}
    assert dict(stage.kept) == {"de": 2, "zh": 1}
    assert stage.per_database == 2


def test_the_section_reports_sent_returned_and_kept_per_language(
    tmp_path: Path,
) -> None:
    training = _training(tmp_path)
    text = "\n".join(section(load_stages(training, tmp_path), training))
    assert text.startswith("## How Adaption was used")
    assert "3 BIRD questions were uploaded" in text
    assert "1 of 6 requested translations did not come back" in text
    assert "dropped 2" in text
    assert "kept 3." in text
    assert "| German (de) | 3 | 2 |" in text
    assert "| All languages | 5 | 3 |" in text
    assert "rank 16, alpha 32, epochs 1 and learning rate 0.0003" in text
    assert "1,234 rows" in text
    assert "Run id" not in text
    assert "Visualize" not in text


def test_a_run_id_appears_only_when_the_training_file_has_one(tmp_path: Path) -> None:
    training = {**_training(tmp_path), "autoscientist_run": "run-7"}
    assert "Run id: run-7." in "\n".join(
        section(load_stages(training, tmp_path), training)
    )


def test_the_dataset_card_version_leaves_out_the_tuning_line(tmp_path: Path) -> None:
    training = _training(tmp_path)
    stages = load_stages(training, tmp_path)
    text = "\n".join(section(stages, training, tuning=False))
    assert "AutoScientist" not in text
    assert "Adaptive Data" in text


def test_no_stages_give_no_text() -> None:
    assert section([], {}) == []
    assert not sentence([])


def test_the_sentence_names_the_service_and_the_counts(tmp_path: Path) -> None:
    stages = load_stages(_training(tmp_path), tmp_path)
    assert sentence(stages) == (
        "Adaption's Adaptive Data translated 3 BIRD questions into 2 languages."
    )
