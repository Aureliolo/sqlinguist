"""Write two PNG charts from base and tuned predictions, for the README.

Usage: pilot-charts BASE_JSONL TUNED_JSONL --dev-json DEV_JSON --out DIR
       [--machine-made it,hi]
Writes DIR/accuracy.png and DIR/hardness.png. Needs the `charts` dependency group.
"""

import argparse
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from matplotlib.figure import Figure

from sqlpilot.summary import (
    LEVELS,
    by_hardness,
    load,
    load_hardness,
    shared,
    summarise,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlpilot.summary import Prediction

# Okabe-Ito, safe for the common kinds of colour blindness.
BASE_COLOUR = "#56B4E9"
TUNED_COLOUR = "#D55E00"
LEVEL_COLOURS = ("#009E73", "#F0E442", "#E69F00", "#CC79A7")
MACHINE_HATCH = "//"
GAP = 1.0
GROUP_WIDTH = 0.8


def positions(languages: Sequence[str], machine_made: Sequence[str]) -> list[float]:
    """Place the human-translated languages first, then a gap, then the machine-made."""
    human = [x for x in languages if x not in machine_made]
    machine = [x for x in languages if x in machine_made]
    start = len(human) + GAP if human and machine else len(human)
    placed = {
        **{x: float(i) for i, x in enumerate(human)},
        **{x: start + i for i, x in enumerate(machine)},
    }
    return [placed[x] for x in languages]


def _order(languages: Sequence[str], machine_made: Sequence[str]) -> list[str]:
    return [x for x in languages if x not in machine_made] + [
        x for x in languages if x in machine_made
    ]


def _frame(
    figure: Figure, languages: Sequence[str], machine_made: Sequence[str]
) -> None:
    axes: Any = figure.axes[0]  # matplotlib is only partly typed
    xs = positions(languages, machine_made)
    axes.set_xticks(xs, list(languages))
    machine = [
        x for x, language in zip(xs, languages, strict=True) if language in machine_made
    ]
    if machine and len(machine) < len(languages):
        axes.axvline(min(machine) - (GAP + 1) / 2, color="grey", linestyle=":")
        axes.text(
            sum(machine) / len(machine),
            1.02,
            "machine-translated",
            transform=axes.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=9,
        )
    axes.spines[["top", "right"]].set_visible(False)


def accuracy_chart(
    base: list[Prediction], tuned: list[Prediction], machine_made: Sequence[str]
) -> Figure:
    """Accuracy per language for base and tuned, with 95% interval whiskers."""
    rows = [{r.language: r for r in summarise(p)} for p in shared(base, tuned)]
    languages = _order([x for x in rows[0] if x in rows[1]], machine_made)
    xs = positions(languages, machine_made)
    figure = Figure(figsize=(9, 4.5), layout="constrained")
    axes: Any = figure.subplots()
    width = GROUP_WIDTH / 2
    for offset, name, colour, table in (
        (-width / 2, "base", BASE_COLOUR, rows[0]),
        (width / 2, "tuned", TUNED_COLOUR, rows[1]),
    ):
        values = [100 * table[x].accuracy for x in languages]
        errors = [
            [100 * table[x].accuracy - 100 * table[x].interval[0] for x in languages],
            [100 * table[x].interval[1] - 100 * table[x].accuracy for x in languages],
        ]
        bars = axes.bar(
            [x + offset for x in xs],
            values,
            width,
            yerr=errors,
            capsize=3,
            color=colour,
            label=name,
        )
        for bar, language in zip(bars, languages, strict=True):
            if language in machine_made:
                bar.set_hatch(MACHINE_HATCH)
    axes.set_ylabel("execution accuracy (%)")
    axes.set_ylim(0, 100)
    axes.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncols=2)
    _frame(figure, languages, machine_made)
    return figure


def hardness_chart(
    base: list[Prediction],
    tuned: list[Prediction],
    labels: Sequence[str],
    machine_made: Sequence[str],
) -> Figure:
    """Tuned minus base accuracy per Spider hardness level, with 95% intervals."""
    rows = by_hardness(base, tuned, labels)
    languages = _order(list(dict.fromkeys(r.language for r in rows)), machine_made)
    xs = positions(languages, machine_made)
    figure = Figure(figsize=(10, 4.5), layout="constrained")
    axes: Any = figure.subplots()
    width = GROUP_WIDTH / len(LEVELS)
    for k, level in enumerate(LEVELS):
        found = {r.language: r for r in rows if r.hardness == level}
        values = [
            100 * (found[x].second_accuracy - found[x].first_accuracy)
            if x in found
            else math.nan
            for x in languages
        ]
        errors = [
            [
                value - 100 * found[x].interval[0] if x in found else 0
                for x, value in zip(languages, values, strict=True)
            ],
            [
                100 * found[x].interval[1] - value if x in found else 0
                for x, value in zip(languages, values, strict=True)
            ],
        ]
        bars = axes.bar(
            [x + (k - (len(LEVELS) - 1) / 2) * width for x in xs],
            values,
            width,
            yerr=errors,
            capsize=2,
            color=LEVEL_COLOURS[k],
            label=level,
        )
        for bar, language in zip(bars, languages, strict=True):
            if language in machine_made:
                bar.set_hatch(MACHINE_HATCH)
    axes.axhline(0, color="black", linewidth=0.8)
    axes.set_ylabel("tuned minus base accuracy (points)")
    axes.legend(title="Spider hardness", loc="best")
    _frame(figure, languages, machine_made)
    return figure


def _save(figure: Figure, path: Path) -> None:
    cast("Any", figure).savefig(path, dpi=150)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("base", type=Path)
    _ = parser.add_argument("tuned", type=Path)
    _ = parser.add_argument("--dev-json", type=Path, required=True)
    _ = parser.add_argument("--out", type=Path, required=True)
    _ = parser.add_argument(
        "--machine-made",
        type=lambda x: tuple(x.split(",")),
        default=("it", "hi"),
        help="comma-separated languages whose questions were machine translated",
    )
    args = parser.parse_args(argv)
    base, tuned = load(args.base), load(args.tuned)
    args.out.mkdir(parents=True, exist_ok=True)
    _save(accuracy_chart(base, tuned, args.machine_made), args.out / "accuracy.png")
    labels = load_hardness(args.dev_json)
    _save(
        hardness_chart(base, tuned, labels, args.machine_made),
        args.out / "hardness.png",
    )


if __name__ == "__main__":
    main()
