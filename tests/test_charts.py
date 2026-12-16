"""The two README charts, drawn from small fixtures."""

from typing import TYPE_CHECKING, Any

import pytest

from sqlpilot.charts import (
    Bars,
    Group,
    Pending,
    accuracy_chart,
    accuracy_rows,
    hardness_chart,
    hardness_rows,
    write_charts,
)
from sqlpilot.scores import Scores, collect

if TYPE_CHECKING:
    from pathlib import Path

    from sqlpilot.summary import Prediction

LABELS = ["easy", "medium", "hard", "extra"] * 5


def _rows(language: str, every: int, count: int = 20) -> list[Prediction]:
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


def _scores(languages: tuple[str, ...] = ("en", "de", "it")) -> Scores:
    base = [r for x in languages for r in _rows(x, 4)]
    tuned = [r for x in languages for r in _rows(x, 2)]
    bird = {"Qwen3.5-4B": _rows("bird", 4, 40), "SQLinguist-4B": _rows("bird", 2, 40)}
    return collect(base, tuned, LABELS, bird)


def test_the_bars_and_gains_come_from_the_counts() -> None:
    rows = accuracy_rows(_scores())
    bars = [r for r in rows if isinstance(r, Bars)]
    english = bars[0]
    assert (english.base, english.tuned, english.gain) == (25.0, 50.0, 25.0)
    assert bars[-1].label == "BIRD dev"
    assert bars[-1].tuned == pytest.approx(50.0)


def test_a_language_with_scores_for_one_model_only_is_pending() -> None:
    base = [*_rows("en", 4), *_rows("vi", 4)]
    tuned = _rows("en", 2)
    scores = collect(base, tuned, LABELS, {})
    rows = accuracy_rows(scores)
    assert Pending("Vietnamese") in rows
    assert Pending("BIRD dev") in rows
    assert all(r.label != "Vietnamese" for r in rows if isinstance(r, Bars))


def test_a_pending_language_fills_in_when_its_scores_land() -> None:
    scored = accuracy_rows(_scores(("en", "vi")))
    labels = [r.label for r in scored if isinstance(r, Bars)]
    assert "Vietnamese" in labels
    assert Pending("Vietnamese") not in scored


def test_machine_translated_languages_sit_in_their_own_group() -> None:
    rows = accuracy_rows(_scores())
    groups = [i for i, r in enumerate(rows) if isinstance(r, Group)]
    machine = rows[groups[1] + 1]
    assert isinstance(machine, Bars)
    assert machine.label == "Italian"
    assert rows[groups[0] + 1].label == "English"  # type: ignore[union-attr]


def test_an_unscored_machine_language_is_left_out_of_the_chart() -> None:
    rows = accuracy_rows(_scores(("en", "it")))
    assert Pending("Hindi") not in rows
    assert all(getattr(r, "label", "") != "Hindi" for r in rows)


def test_no_machine_group_when_no_machine_language_is_scored() -> None:
    rows = accuracy_rows(_scores(("en", "de")))
    labels = [r.label for r in rows if isinstance(r, Group)]
    assert "Spider dev, our machine translations" not in labels


def test_hindi_is_machine_translated_whatever_its_score() -> None:
    rows = accuracy_rows(_scores(("en", "hi")))
    groups = [i for i, r in enumerate(rows) if isinstance(r, Group)]
    assert rows[groups[1] + 1].label == "Hindi"  # type: ignore[union-attr]


def test_the_hardness_rows_have_a_pair_of_bars_per_level() -> None:
    rows = hardness_rows(_scores())
    assert sum(isinstance(r, Bars) for r in rows) == 4


def test_labels_do_not_overlap_at_the_display_width() -> None:
    figure = accuracy_chart(_scores(("en", "de", "fr", "es", "zh", "ja", "vi", "pt")))
    canvas: Any = figure.canvas
    canvas.draw()
    renderer: Any = canvas.get_renderer()
    boxes: list[Any] = [
        t.get_window_extent(renderer) for t in figure.axes[0].texts if t.get_text()
    ]
    for i, one in enumerate(boxes):
        for other in boxes[i + 1 :]:
            assert not one.overlaps(other)


def test_both_charts_are_written_as_pngs(tmp_path: Path) -> None:
    write_charts(_scores(), tmp_path)
    for name in ("accuracy.png", "hardness.png"):
        assert (tmp_path / name).read_bytes().startswith(b"\x89PNG")
    assert hardness_chart(_scores()).axes
