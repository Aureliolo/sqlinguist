"""Write one static HTML page showing where the tuned model beats the base model.

Usage: pilot-demo BASE_JSONL TUNED_JSONL --dev-json DEV_EN --out DIR
       [--machine-made it,hi]
Writes DIR/index.html. Questions are the English ones from DEV_EN, matched by id.
"""

import argparse
import json
from html import escape
from pathlib import Path
from typing import TYPE_CHECKING

from sqlpilot.summary import compare, load, shared

if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlpilot.summary import Prediction

WINS = 8
FAILURES = 2
STYLE = """
html, body { height: 100%; margin: 0; overflow: hidden; }
body { font: 12px/1.3 sans-serif; display: flex; flex-direction: column; }
input { display: none; }
nav { display: flex; gap: 4px; padding: 6px; background: #eee; }
nav label { padding: 4px 10px; cursor: pointer; border-radius: 4px; }
.view { display: none; flex: 1; min-height: 0; padding: 8px 12px; overflow: hidden; }
h2 { margin: 0 0 6px; font-size: 14px; }
table { border-collapse: collapse; }
td, th { padding: 3px 14px 3px 0; text-align: left; }
.grid { display: grid; grid-template-columns: 1fr 1fr; gap: 6px 12px; }
.ex { border: 1px solid #ccc; border-radius: 4px; padding: 3px 6px; min-width: 0; }
.ex.fail { border-color: #c00; background: #fff4f4; }
.ex div { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.ex b { display: inline-block; width: 4.5em; }
.tag { color: #c00; font-weight: bold; }
"""


RULE = """
#rN:checked ~ #vN { display: block; }
#rN:checked ~ nav label[for=rN] { background: #36c; color: #fff; }
"""


def _text(value: str) -> str:
    return escape(value, quote=True)


def _line(label: str, value: str) -> str:
    return f'<div title="{_text(value)}"><b>{label}</b>{_text(value)}</div>'


def _example(question: str, gold: str, base: str, tuned: str, *, fail: bool) -> str:
    tag = '<span class="tag">both wrong</span> ' if fail else ""
    return (
        f'<div class="ex{" fail" if fail else ""}">'
        f'<div title="{_text(question)}">{tag}<b>question</b>{_text(question)}</div>'
        f"{_line('gold', gold)}{_line('base', base)}{_line('tuned', tuned)}</div>"
    )


def _view(
    language: str,
    base: dict[int, Prediction],
    tuned: dict[int, Prediction],
    questions: Sequence[str],
) -> str:
    ids = sorted(i for i in base if i in tuned)

    def pick(*, tuned_right: bool, count: int) -> list[int]:
        found = [
            i
            for i in ids
            if not base[i]["correct"] and tuned[i]["correct"] == tuned_right
        ]
        return sorted(found, key=lambda i: (len(questions[i]), i))[:count]

    def card(i: int, *, fail: bool) -> str:
        return _example(
            questions[i],
            tuned[i]["gold"],
            base[i]["prediction"],
            tuned[i]["prediction"],
            fail=fail,
        )

    cards = [card(i, fail=False) for i in pick(tuned_right=True, count=WINS)]
    cards += [card(i, fail=True) for i in pick(tuned_right=False, count=FAILURES)]
    heading = f"{_text(language)}: tuned right and base wrong, then failures of both"
    return f'<h2>{heading}</h2><div class="grid">{"".join(cards)}</div>'


def build(
    base: list[Prediction],
    tuned: list[Prediction],
    questions: Sequence[str],
    machine_made: Sequence[str],
) -> str:
    """Return the page, with an overview and one view per language."""
    differences = compare(base, tuned)
    out_of_range = sorted({
        p["id"] for p in shared(base, tuned)[0] if not 0 <= p["id"] < len(questions)
    })
    if out_of_range:
        msg = f"question id {out_of_range[0]} has no question among {len(questions)}"
        raise ValueError(msg)
    base_by, tuned_by = (
        {
            language: {p["id"]: p for p in predictions if p["language"] == language}
            for language in (d.language for d in differences)
        }
        for predictions in (base, tuned)
    )
    names = ["overview", *(d.language for d in differences)]
    radios = "".join(
        f'<input type="radio" name="v" id="r{n}"{" checked" if n == 0 else ""}>'
        for n in range(len(names))
    )
    tabs = "".join(
        f'<label for="r{n}">{_text(name)}</label>' for n, name in enumerate(names)
    )
    rules = "".join(RULE.replace("N", str(n)) for n in range(len(names)))
    rows = "".join(
        "".join([
            f"<tr><td>{_text(d.language)}",
            " (machine-translated)" if d.language in machine_made else "",
            f"</td><td>{100 * d.first_accuracy:.1f}%</td>",
            f"<td>{100 * d.second_accuracy:.1f}%</td><td>{d.questions}</td></tr>",
        ])
        for d in differences
    )
    views = [
        "".join([
            '<section class="view" id="v0"><h2>Execution accuracy</h2><table>',
            "<tr><th>language</th><th>base</th><th>tuned</th><th>questions</th></tr>",
            f"{rows}</table></section>",
        ])
    ]
    views.extend(
        "".join([
            f'<section class="view" id="v{n}">',
            _view(d.language, base_by[d.language], tuned_by[d.language], questions),
            "</section>",
        ])
        for n, d in enumerate(differences, start=1)
    )
    return "".join([
        '<!doctype html><html lang="en"><head><meta charset="utf-8">',
        f"<title>Base against tuned</title><style>{STYLE}{rules}</style></head><body>",
        f"{radios}<nav>{tabs}</nav>{''.join(views)}</body></html>\n",
    ])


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
    items = json.loads(args.dev_json.read_text(encoding="utf-8"))
    questions = [str(item["question"]) for item in items]
    page = build(load(args.base), load(args.tuned), questions, args.machine_made)
    args.out.mkdir(parents=True, exist_ok=True)
    _ = (args.out / "index.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
