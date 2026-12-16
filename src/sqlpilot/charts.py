"""Write the two PNG charts of the release: paired bars per test set.

The rows come from sqlpilot.scores. Needs the `charts` dependency group.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch, Rectangle

from sqlpilot.scores import BASE, HUMAN, NAME, NAMES, Scores
from sqlpilot.summary import LEVELS

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from sqlpilot.summary import Difference

type Drawn = Any  # matplotlib is only partly typed
FONTS = ["Segoe UI", "DejaVu Sans"]
SURFACE, INK, INK2, GRID, AXIS = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BASE_COLOUR, TUNED_COLOUR = "#a3a3a3", "#257de0"
SCALE = 2  # render pixels per display pixel
DPI = 200
WIDTH = 800 * SCALE
BAR = 13 * SCALE
PAIR_GAP = 2 * SCALE
ROW_GAP = 11 * SCALE
GROUP_HEIGHT = 28 * SCALE
PENDING_HEIGHT = 24 * SCALE
RADIUS = 4 * SCALE
LABEL_WIDTH = 150 * SCALE
GAIN_WIDTH = 64 * SCALE
PLOT_WIDTH = WIDTH - LABEL_WIDTH - GAIN_WIDTH - 44 * SCALE
MARGIN = 16 * SCALE
TOP = 96 * SCALE
BOTTOM = 34 * SCALE
TICKS = (0, 25, 50, 75, 100)
SUBTITLE = (
    "Share of questions where the generated SQL returns the right rows."
    " Greedy decoding."
)


@dataclass(frozen=True)
class Group:
    label: str


@dataclass(frozen=True)
class Bars:
    label: str
    base: float  # percent
    tuned: float
    gain: float  # points


@dataclass(frozen=True)
class Pending:
    label: str


type Row = Group | Bars | Pending


def _points(pair: Difference) -> Bars:
    return Bars(
        "", 100 * pair.first_accuracy, 100 * pair.second_accuracy, 100 * pair.difference
    )


def _named(pair: Difference, label: str) -> Bars:
    found = _points(pair)
    return Bars(label, found.base, found.tuned, found.gain)


def _label(language: str, pair: Difference, expected: int) -> str:
    name = NAMES[language]
    return (
        name if pair.questions == expected else f"{name} ({pair.questions:,} questions)"
    )


def _block(
    scores: Scores, languages: Sequence[str], *, first: str | None = None
) -> list[Row]:
    """Scored languages by tuned accuracy, one fixed first, then the pending ones."""
    done = [x for x in languages if x in scores.spider]
    done.sort(
        key=lambda x: (x != first, -scores.spider[x].second_accuracy),
    )
    return [
        *(
            _named(scores.spider[x], _label(x, scores.spider[x], scores.questions))
            for x in done
        ),
        *(Pending(NAMES[x]) for x in languages if x not in scores.spider),
    ]


def accuracy_rows(scores: Scores) -> list[Row]:
    bird = scores.bird
    machine = scores.machine_languages()
    return [
        Group(
            f"Spider dev, human-checked questions ({scores.questions:,} per language)"
        ),
        *_block(scores, HUMAN, first="en"),
        *(
            [
                Group("Spider dev, our machine translations"),
                *_block(scores, machine),
            ]
            if machine
            else []
        ),
        Group(
            f"BIRD dev, English ({bird.questions:,} questions)"
            if bird
            else "BIRD dev, English"
        ),
        _named(bird, "BIRD dev") if bird else Pending("BIRD dev"),
    ]


def hardness_rows(scores: Scores) -> list[Row]:
    found = {r.hardness: r for r in scores.hardness}
    return [
        Bars(
            level.capitalize() if level != "extra" else "Extra hard",
            100 * found[level].first_accuracy,
            100 * found[level].second_accuracy,
            100 * (found[level].second_accuracy - found[level].first_accuracy),
        )
        for level in LEVELS
        if level in found
    ]


def _height(row: Row) -> int:
    if isinstance(row, Group):
        return GROUP_HEIGHT
    if isinstance(row, Pending):
        return PENDING_HEIGHT
    return 2 * BAR + PAIR_GAP + ROW_GAP


def _fs(pixels: float) -> float:
    return pixels * SCALE * 72 / DPI


def _bar(axes: Drawn, y: float, value: float, colour: str) -> float:
    width = PLOT_WIDTH * value / 100
    for patch in (
        FancyBboxPatch(
            (LABEL_WIDTH, y),
            width,
            BAR,
            boxstyle=f"round,pad=0,rounding_size={RADIUS}",
            fc=colour,
            ec="none",
            zorder=3,
        ),
        Rectangle((LABEL_WIDTH, y), RADIUS, BAR, fc=colour, ec="none", zorder=3),
    ):
        axes.add_patch(patch)
    return LABEL_WIDTH + width


def draw(rows: Sequence[Row], title: str, subtitle: str) -> Figure:
    """Draw the rows as one figure, 800 display pixels wide at 2x."""
    height = TOP + BOTTOM + sum(_height(r) for r in rows)
    figure = Figure(figsize=(WIDTH / DPI, height / DPI), dpi=DPI, facecolor=SURFACE)
    _ = FigureCanvasAgg(figure)
    axes: Drawn = figure.subplots()
    axes.set_position((0, 0, 1, 1))
    axes.set_xlim(0, WIDTH)
    axes.set_ylim(height, 0)
    axes.axis("off")

    def text(
        x: float, y: float, value: str, size: float, colour: str, **style: object
    ) -> Drawn:
        return axes.text(
            x,
            y,
            value,
            fontsize=_fs(size),
            color=colour,
            family=FONTS,
            va="center",
            **style,
        )

    text(MARGIN, 22 * SCALE, title, 17, INK, weight="semibold")
    text(MARGIN, 46 * SCALE, subtitle, 12.5, INK2)
    legend = MARGIN
    for name, colour in ((f"{BASE} (base)", BASE_COLOUR), (NAME, TUNED_COLOUR)):
        axes.add_patch(
            FancyBboxPatch(
                (legend, 70 * SCALE),
                12 * SCALE,
                12 * SCALE,
                boxstyle=f"round,pad=0,rounding_size={3 * SCALE}",
                fc=colour,
                ec="none",
            )
        )
        text(legend + 18 * SCALE, 76 * SCALE, name, 12.5, INK)
        legend += (len(name) * 7.4 + 44) * SCALE
    text(WIDTH - MARGIN, 76 * SCALE, "Gain (points)", 12, INK2, ha="right")
    y = float(TOP)
    spans: list[tuple[float, float]] = []
    for row in rows:
        if isinstance(row, Group):
            text(
                MARGIN, y + GROUP_HEIGHT * 0.62, row.label, 12, INK2, weight="semibold"
            )
        elif isinstance(row, Pending):
            middle = y + PENDING_HEIGHT / 2 - 3 * SCALE
            text(MARGIN, middle, row.label, 13, INK)
            text(LABEL_WIDTH + 6 * SCALE, middle, "pending", 12, INK2, style="italic")
        else:
            middle = y + BAR + PAIR_GAP / 2
            spans.append((y - ROW_GAP / 2, y + 2 * BAR + PAIR_GAP + ROW_GAP / 2))
            text(MARGIN, middle, row.label, 13, INK)
            box = {"fc": SURFACE, "ec": "none", "pad": 1}
            end = _bar(axes, y, row.base, BASE_COLOUR)
            text(end + 6 * SCALE, y + BAR / 2, f"{row.base:.1f}%", 12, INK2, bbox=box)
            second = y + BAR + PAIR_GAP
            end = _bar(axes, second, row.tuned, TUNED_COLOUR)
            text(
                end + 6 * SCALE,
                second + BAR / 2,
                f"{row.tuned:.1f}%",
                12.5,
                INK,
                weight="semibold",
                bbox=box,
            )
            text(
                WIDTH - MARGIN,
                middle,
                f"{row.gain:+.1f}",
                13,
                INK,
                weight="semibold",
                ha="right",
            )
        y += _height(row)
    for tick in TICKS:
        x = LABEL_WIDTH + PLOT_WIDTH * tick / 100
        for start, end in spans:
            _ = axes.plot(
                [x, x],
                [start, end],
                color=AXIS if tick == 0 else GRID,
                lw=0.75,
                zorder=1,
                solid_capstyle="butt",
            )
        text(x, y - ROW_GAP / 2 + 14 * SCALE, f"{tick}%", 11.5, INK2, ha="center")
    return figure


def accuracy_chart(scores: Scores) -> Figure:
    return draw(
        accuracy_rows(scores), "Execution accuracy before and after tuning", SUBTITLE
    )


def hardness_chart(scores: Scores) -> Figure:
    count = sum(r.questions for r in scores.hardness)
    subtitle = (
        f"Spider dev, {scores.count_word()} human-checked languages pooled"
        f" ({count:,} questions)"
    )
    return draw(hardness_rows(scores), "Accuracy by Spider hardness level", subtitle)


def write_charts(scores: Scores, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    cast("Any", accuracy_chart(scores)).savefig(
        out / "accuracy.png", dpi=DPI, facecolor=SURFACE
    )
    cast("Any", hardness_chart(scores)).savefig(
        out / "hardness.png", dpi=DPI, facecolor=SURFACE
    )
