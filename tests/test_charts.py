"""The two README charts, drawn from small fixtures."""

import json
from typing import TYPE_CHECKING, Any

from sqlpilot.charts import (
    MACHINE_HATCH,
    accuracy_chart,
    hardness_chart,
    main,
    positions,
)

if TYPE_CHECKING:
    from pathlib import Path

    from sqlpilot.summary import Prediction

LANGUAGES = ("en", "de", "it")
LABELS = ["easy", "medium", "hard", "extra"] * 5


def rows(correct_every: int) -> list[Prediction]:
    return [
        {
            "id": i,
            "language": language,
            "prediction": "",
            "gold": "",
            "correct": i % correct_every == 0,
            "seconds": 1.0,
        }
        for language in LANGUAGES
        for i in range(20)
    ]


def test_machine_made_languages_sit_after_a_gap() -> None:
    assert positions(("en", "it", "de", "hi"), ("it", "hi")) == [0.0, 3.0, 1.0, 4.0]
    assert positions(("en", "de"), ("it",)) == [0.0, 1.0]


def test_the_accuracy_chart_sets_machine_made_bars_apart_with_a_label() -> None:
    figure = accuracy_chart(rows(4), rows(2), ("it",))
    axes: Any = figure.axes[0]
    hatched = [p for p in axes.patches if p.get_hatch() == MACHINE_HATCH]
    assert len(hatched) == 2
    assert "machine-translated" in [t.get_text() for t in axes.texts]
    assert [t.get_text() for t in axes.get_xticklabels()] == ["en", "de", "it"]


def test_the_hardness_chart_has_a_bar_per_language_and_level() -> None:
    figure = hardness_chart(rows(4), rows(2), LABELS, ("it",))
    axes: Any = figure.axes[0]
    bars = [p for p in axes.patches if p.get_width() < 1]
    assert len(bars) == 12
    assert sum(p.get_hatch() == MACHINE_HATCH for p in bars) == 4


def test_the_command_writes_both_pngs(tmp_path: Path) -> None:
    dev_json = tmp_path / "dev.json"
    easy = {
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
    _ = dev_json.write_text(json.dumps([{"sql": easy}] * 20), encoding="utf-8")
    paths = [tmp_path / "base.jsonl", tmp_path / "tuned.jsonl"]
    for path, every in zip(paths, (4, 2), strict=True):
        _ = path.write_text(
            "".join(json.dumps(r) + "\n" for r in rows(every)), encoding="utf-8"
        )
    out = tmp_path / "charts"
    main([*map(str, paths), "--dev-json", str(dev_json), "--out", str(out)])
    for name in ("accuracy.png", "hardness.png"):
        assert (out / name).read_bytes().startswith(b"\x89PNG")
