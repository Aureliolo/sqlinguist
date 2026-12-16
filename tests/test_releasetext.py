"""The README results and the submission draft: numbers come from the files."""

import json
import re
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from sqlpilot.releasetext import (
    NAME,
    Inputs,
    main,
    replace_region,
    results_section,
    submission,
)

if TYPE_CHECKING:
    from sqlpilot.summary import Prediction


def _rows(language: str, every: int, count: int = 100) -> list[Prediction]:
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


def _inputs(*, previous: bool = False, bird: bool = False) -> Inputs:
    manifest = [
        {"source": "spider", "db_id": "a", "language": "en"},
        {"source": "spider", "db_id": "b", "language": "de"},
        {"source": "bird", "db_id": "c", "language": "en"},
    ]
    training = {"rank": 16, "alpha": 32, "epochs": 1, "learning_rate": 0.0003}
    return Inputs(
        [*_rows("en", 4), *_rows("it", 4)],
        [*_rows("en", 2), *_rows("it", 2)],
        [*_rows("en", 3), *_rows("it", 3)] if previous else [],
        (
            ("Qwen3.5-4B", _rows("bird", 4, 40)),
            (NAME, _rows("bird", 2, 40)),
            ("OmniSQL-7B", _rows("bird", 4, 40)),
        )
        if bird
        else (),
        ("it",),
        training,
        manifest,
        2,
    )


def test_the_results_table_reads_every_number_from_the_rows() -> None:
    text = "\n".join(results_section(_inputs()))
    assert "| English (en) | 25.0% | 50.0% | +25.0 |" in text
    assert "| All human-checked languages | 25.0% | 50.0% | +25.0 |" in text
    assert (
        "| Italian (it), machine-translated test set | 25.0% | 50.0% | +25.0 |" in text
    )
    assert "100 questions per language" in text
    assert "trained on 3 rows from Spider (2 rows) and BIRD (1 rows)" in text


def test_the_first_release_and_bird_paragraphs_appear_only_when_given() -> None:
    plain = "\n".join(results_section(_inputs()))
    assert "first release" not in plain
    assert "On BIRD dev" not in plain
    text = "\n".join(results_section(_inputs(previous=True, bird=True)))
    assert (
        "Against the first release of SQLinguist-4B, the new model scores 50.0%" in text
    )
    assert text.count("On BIRD dev") == 1
    assert "On BIRD dev (40 English questions), Qwen3.5-4B scores 25.0%" in text
    assert "a change of +25.0 points with a paired 95% interval of [" in text
    assert "a supervised fine-tune nearly twice this size, reports 63.9%" in text
    assert "(https://arxiv.org/abs/2503.02240, Table 4)" in text
    assert "OmniSQL-7B scored" not in text
    assert "reports 63.9%" not in "\n".join(results_section(_inputs(previous=True)))


def test_the_submission_gives_the_pooled_and_the_range_from_the_rows() -> None:
    text = "\n".join(submission(_inputs(previous=True, bird=True)))
    assert "rank 16, alpha 32, 1 epoch, learning rate 0.0003" in text
    assert (
        "from +25.0 to +25.0 points across 2 languages, every interval above zero"
        in text
    )
    assert "rises from 25.0% to 50.0%" in text
    assert text.count("On BIRD dev") == 1
    assert "Qwen3.5-4B scores 25.0% and SQLinguist-4B scores 50.0%" in text
    assert "so this is not a general comparison" not in text
    assert "Our first release scores 34.0%" in text


def test_the_table_gains_a_gap_column_and_a_sentence_worded_from_the_numbers() -> None:
    inputs = _inputs()
    inputs.base[:] = [*_rows("en", 4), *_rows("it", 5)]
    inputs.tuned[:] = [*_rows("en", 2), *_rows("it", 2)]
    text = "\n".join(results_section(inputs))
    assert "| Gap to English, base / tuned |" in text
    assert "| -5.0 / +0.0 |" in text
    assert "the gap to English is -5.0 points for Qwen3.5-4B and +0.0 points" in text
    assert "so it narrowed by 5.0 points" in text
    same = "\n".join(results_section(_inputs()))
    assert "so it did not change" in same
    assert "closes that gap" not in "\n".join(submission(inputs))


def test_a_widening_gap_is_said_to_widen() -> None:
    inputs = _inputs()
    inputs.base[:] = [*_rows("en", 4), *_rows("it", 4)]
    inputs.tuned[:] = [*_rows("en", 2), *_rows("it", 5)]
    assert "so it widened by" in "\n".join(results_section(inputs))


def test_the_title_counts_the_scored_languages_and_the_text_makes_no_speed_claim() -> (
    None
):
    text = "\n".join(submission(_inputs(previous=True, bird=True)))
    assert "SQLinguist-4B: text-to-SQL in 2 languages" in text
    assert "ten languages" not in text
    assert "closes that gap" not in text
    for banned in ("seconds", "faster", "consumer GPU", "reinforcement learning"):
        assert banned not in text
        assert banned not in "\n".join(results_section(_inputs(bird=True)))
    assert "chosen by their scores on Spider dev" in text
    assert "BIRD dev was not used for any choice" not in text
    assert "Errors on BIRD dev shaped the v2 prompt" in text
    tuned = re.search(r"tuned on questions in (\d+) languages", text)
    rows = re.search(r"Spider rows are questions in (\d+) languages", text)
    assert tuned
    assert rows
    assert tuned.group(1) == rows.group(1)
    assert "checked by database name" in text


def test_partial_base_scores_are_refused() -> None:
    inputs = _inputs()
    inputs.base[:] = [*_rows("en", 4), *_rows("it", 4, 50)]
    with pytest.raises(ValueError, match="same languages"):
        _ = results_section(inputs)
    inputs.base[:] = _rows("en", 4)
    with pytest.raises(ValueError, match="same languages"):
        _ = submission(inputs)


def test_a_run_missing_a_named_language_is_refused() -> None:
    inputs = replace(_inputs(), expected_languages=10)
    with pytest.raises(ValueError, match="10 languages but the scores hold 2"):
        _ = results_section(inputs)
    with pytest.raises(ValueError, match="10 languages"):
        _ = submission(inputs)


def test_the_previous_release_reading_follows_the_interval() -> None:
    def text(previous: list[Prediction]) -> str:
        inputs = replace(_inputs(), previous=previous)
        return "\n".join(results_section(inputs)) + "\n".join(submission(inputs))

    behind = text([*_rows("en", 1), *_rows("it", 1)])
    assert "behind, with the interval below zero" in behind
    assert "ahead" not in behind
    level = text([*_rows("en", 2), *_rows("it", 2)])
    assert "level within noise" in level
    assert "points ahead" not in level
    ahead = text([*_rows("en", 4), *_rows("it", 4)])
    assert "ahead, with the interval above zero" in ahead


def test_a_voting_row_is_reported_apart_and_the_caveat_speaks_of_greedy_only() -> None:
    inputs = _inputs(bird=True)
    label = f"{NAME}, majority vote over 8 samples (not greedy)"
    inputs = replace(inputs, bird=(*inputs.bird, (label, _rows("bird", 1, 40))))
    for text in ("\n".join(results_section(inputs)), "\n".join(submission(inputs))):
        assert "Voting scores, reported apart from the greedy ones" in text
        assert f"{label} 100.0%" in text
        assert "OmniSQL-7B scored" not in text
        greedy = text.split("Voting scores")[0]
        assert "majority vote" not in greedy


def test_a_formula_1_row_in_the_training_data_is_refused() -> None:
    inputs = _inputs()
    inputs.manifest.append({"source": "bird", "db_id": "formula_1", "language": "en"})
    with pytest.raises(ValueError, match="formula_1"):
        _ = results_section(inputs)


def test_only_the_region_up_to_reproduce_is_replaced() -> None:
    readme = "# T\n\n## Results\n\nold\n\n## Reproduce\n\nkeep\n"
    new = replace_region(readme, ["## Results", "", "fresh", ""])
    assert new == "# T\n\n## Results\n\nfresh\n\n## Reproduce\n\nkeep\n"
    with pytest.raises(ValueError, match="no Results"):
        _ = replace_region("# T\n", [])


def test_the_command_writes_both_files(tmp_path: Path) -> None:
    def write(name: str, rows: list[Prediction]) -> Path:
        path = tmp_path / name
        _ = path.write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")
        return path

    manifest = tmp_path / "manifest.jsonl"
    _ = manifest.write_text(
        json.dumps({"source": "spider", "db_id": "a", "language": "en"}) + "\n", "utf-8"
    )
    training = tmp_path / "training.json"
    _ = training.write_text(
        json.dumps({
            "train_file": "manifest.jsonl",
            "rank": 16,
            "alpha": 32,
            "epochs": 1,
            "learning_rate": 0.0003,
        }),
        "utf-8",
    )
    readme = tmp_path / "README.md"
    _ = readme.write_text("## Results\n\nold\n\n## Reproduce\n", "utf-8")
    main([
        str(write("base.jsonl", _rows("en", 4))),
        str(write("tuned.jsonl", _rows("en", 2))),
        "--languages", "1",
        "--training", str(training),
        "--readme", str(readme),
        "--submission", str(tmp_path / "submission.md"),
    ])  # fmt: skip
    assert "| English (en) | 25.0% | 50.0% | +25.0 |" in readme.read_text("utf-8")
    assert "## Reproduce" in readme.read_text("utf-8")
    assert "rises from 25.0% to 50.0%" in (tmp_path / "submission.md").read_text(
        "utf-8"
    )


def test_readme_limitations_do_not_claim_bird_dev_unused() -> None:
    readme = (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8")
    assert "BIRD dev was not used for any choice" not in readme
