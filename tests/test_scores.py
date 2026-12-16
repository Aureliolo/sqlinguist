"""Scores: which languages count, which are machine-made and the readings."""

from typing import Any

import pytest

from sqlpilot.scores import HUMAN, MACHINE, collect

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


def test_italian_and_hindi_are_machine_made_whatever_their_score() -> None:
    both = [*_rows("en", 4), *_rows("it", 1), *_rows("hi", 1)]
    better = [*_rows("en", 2), *_rows("it", 1), *_rows("hi", 1)]
    scores = collect(both, better, LABELS, {})
    assert scores.machine_languages() == ["it", "hi"]
    assert scores.human_languages() == ["en"]
    assert set(MACHINE).isdisjoint(HUMAN)


def test_the_pooled_figure_leaves_machine_languages_out() -> None:
    scores = collect(
        [*_rows("en", 4), *_rows("it", 1)],
        [*_rows("en", 2), *_rows("it", 1)],
        LABELS,
        {},
    )
    assert scores.human is not None
    assert scores.human.questions == 20


def test_a_language_with_one_model_only_is_not_scored() -> None:
    scores = collect([*_rows("en", 4), *_rows("vi", 4)], _rows("en", 2), LABELS, {})
    assert list(scores.spider) == ["en"]


def test_an_unknown_language_is_refused() -> None:
    with pytest.raises(ValueError, match="xx"):
        _ = collect(_rows("en", 4), _rows("xx", 2), LABELS, {})


def test_bird_and_the_first_release_come_from_their_files() -> None:
    bird = {
        "Qwen3.5-4B": _rows("bird", 4, 40),
        "SQLinguist-4B": _rows("bird", 2, 40),
        "SQLinguist-4B v1": _rows("bird", 3, 40),
        "OmniSQL-7B": _rows("bird", 2, 40),
    }
    scores = collect(
        _rows("en", 4), _rows("en", 2), LABELS, bird, previous=_rows("en", 3)
    )
    assert scores.bird is not None
    assert scores.bird.second_accuracy == pytest.approx(0.5)
    assert scores.omnisql == pytest.approx(0.5)
    assert scores.previous is not None
    assert scores.previous.languages == 1
    assert scores.previous.bird == pytest.approx(14 / 40)


def test_the_largest_gain_names_a_hardness_level() -> None:
    scores = collect(_rows("en", 4), _rows("en", 2), LABELS, {})
    found = scores.largest_gain()
    assert found is not None
    assert found.second_accuracy > found.first_accuracy
    assert scores.count_word() == "one"
