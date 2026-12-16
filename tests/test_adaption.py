"""What Adaption's tools did, counted from the build files."""

import json
from typing import TYPE_CHECKING, Any

from sqlpilot.adaption import Totals, load_stages, totals, translation_table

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


def test_the_totals_count_the_asked_returned_and_kept_translations(
    tmp_path: Path,
) -> None:
    found = totals(load_stages(_training(tmp_path), tmp_path))
    assert found == Totals(languages=2, asked=6, returned=5, kept=3, sent=3)


def test_the_table_lists_returned_and_kept_per_language_and_in_all(
    tmp_path: Path,
) -> None:
    text = "\n".join(translation_table(load_stages(_training(tmp_path), tmp_path)))
    assert "| Language | BIRD returned | BIRD kept |" in text
    assert "| German | 3 | 2 |" in text
    assert "| **All** | **5** | **3** |" in text
