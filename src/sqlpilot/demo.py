"""Write one static HTML page showing where the tuned model beats the base model.

Usage: pilot-demo BASE_JSONL TUNED_JSONL --dev-json DEV_EN --out DIR
       [--data DIR] [--extra LANG=PATH] [--machine-made it,hi]
Writes DIR/index.html. Each view shows its language's questions, read like pilot.py
reads them (under --data, or from --extra LANG=PATH), matched by id. An id missing
there shows the English text, marked.
"""

import argparse
import json
import re
import tempfile
from html import escape
from pathlib import Path
from typing import TYPE_CHECKING

from sqlpilot.pilot import LANGUAGES, dev_file
from sqlpilot.release import NAMES
from sqlpilot.summary import compare, load, shared

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from sqlpilot.summary import Difference, Prediction

CODE = re.compile(r"[a-z]{2,3}(-[A-Za-z]{2,4})?")
WINS = 8
FAILURES = 2
INTRO = (
    "A 4B model tuned to write SQL from questions in {count}, scored by"
    " running its SQL on the Spider databases. Base is the model before tuning."
)
STYLE = """
html, body { height: 100%; margin: 0; overflow: hidden; }
body {
  font: 13px/1.3 sans-serif; color: #1a1a1a;
  display: flex; flex-direction: column;
}
header { order: 0; padding: 8px 12px 6px; }
header h1 { margin: 0; font-size: 16px; }
header p { margin: 2px 0 0; color: #444; }
nav {
  order: 1; display: flex; flex-wrap: wrap; gap: 4px; padding: 6px;
  background: #eee;
}
nav a {
  padding: 4px 10px; border-radius: 4px; color: inherit; text-decoration: none;
}
.view {
  order: 3; display: none; flex: 1; min-height: 0; padding: 8px 12px;
  overflow: hidden;
}
#overview { display: block; }
.view:target { display: block; }
.view:target ~ #overview { display: none; }
nav a[href="#overview"] { background: #1f5fbf; color: #fff; }
.view:not(#overview):target ~ nav a[href="#overview"] {
  background: none; color: inherit;
}
h2 { margin: 0 0 6px; font-size: 14px; }
.legend { display: flex; gap: 16px; margin: 0 0 6px; }
.key { display: inline-block; width: 10px; height: 10px; margin-right: 4px; }
.rows {
  display: grid; grid-template-columns: 11em minmax(120px, 1fr) 11em 21em;
  gap: 5px 12px; align-items: center;
}
.head { font-weight: bold; }
.bars { background: #f3f3f3; }
.bar { height: 9px; margin: 2px 0; }
.base { background: #8a8f98; }
.tuned { background: #1f5fbf; }
.grid { display: grid; grid-template-columns: 1fr 1fr; gap: 6px 12px; }
.ex { border: 1px solid #ccc; border-radius: 4px; padding: 3px 6px; min-width: 0; }
.ex.fail { border-color: #c00; background: #fff4f4; }
.ex div { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.ex b { display: inline-block; width: 4.5em; }
.tag { color: #c00; font-weight: bold; }
@media (max-width: 760px) {
  .rows { grid-template-columns: 5.5em minmax(40px, 1fr) 6em 8em; gap: 5px 6px; }
}
"""
RULE = """
#N:target ~ nav a[href="#N"] { background: #1f5fbf; color: #fff; }
"""


def _label(language: str, machine_made: Sequence[str]) -> str:
    name = NAMES.get(language, language)
    return f"{name} (machine-translated)" if language in machine_made else name


def _tab(name: str, machine_made: Sequence[str]) -> str:
    return "Overview" if name == "overview" else _label(name, machine_made)


def _points(value: float) -> str:
    return f"{100 * value:+.1f}"


def _row(d: Difference, machine_made: Sequence[str]) -> str:
    first, second = 100 * d.first_accuracy, 100 * d.second_accuracy
    low, high = _points(d.interval[0]), _points(d.interval[1])
    return "".join([
        f"<div>{_text(_label(d.language, machine_made))}</div>",
        '<div class="bars">',
        f'<div class="bar base" style="width:{first:.1f}%"></div>',
        f'<div class="bar tuned" style="width:{second:.1f}%"></div>',
        "</div>",
        f"<div>{first:.1f}% to {second:.1f}%</div>",
        f"<div><strong>{_points(d.difference)} points</strong> ",
        f"({low} to {high}), {d.questions} questions</div>",
    ])


def _overview(differences: Sequence[Difference], machine_made: Sequence[str]) -> str:
    rows = "".join(_row(d, machine_made) for d in differences)
    return "".join([
        "<h2>Execution accuracy by language, base against tuned</h2>",
        '<p class="legend"><span><span class="key base"></span>base</span>',
        '<span><span class="key tuned"></span>tuned</span>',
        "<span>Bars run from 0 to 100%.</span></p>",
        '<div class="rows">',
        *(
            f'<div class="head">{name}</div>'
            for name in (
                "language",
                "accuracy",
                "base to tuned",
                "change in points (95% interval)",
            )
        ),
        f"{rows}</div>",
    ])


def _text(value: str) -> str:
    return escape(value, quote=True)


def _line(label: str, value: str) -> str:
    return f'<div title="{_text(value)}"><b>{label}</b>{_text(value)}</div>'


def _example(
    question: str, gold: str, base: str, tuned: str, tags: Sequence[str]
) -> str:
    fail = "both wrong" in tags
    tag = "".join(f'<span class="tag">{t}</span> ' for t in tags)
    return (
        f'<div class="ex{" fail" if fail else ""}">'
        f'<div title="{_text(question)}">{tag}<b>question</b>{_text(question)}</div>'
        f"{_line('gold', gold)}{_line('base', base)}{_line('tuned', tuned)}</div>"
    )


def _view(
    label: str,
    base: dict[int, Prediction],
    tuned: dict[int, Prediction],
    questions: Sequence[str],
    english: Sequence[str],
) -> str:
    ids = sorted(i for i in base if i in tuned)

    def text(i: int) -> str:
        return questions[i] if i < len(questions) else english[i]

    def pick(*, tuned_right: bool, count: int) -> list[int]:
        found = [
            i
            for i in ids
            if not base[i]["correct"] and tuned[i]["correct"] == tuned_right
        ]
        return sorted(found, key=lambda i: (len(text(i)), i))[:count]

    def card(i: int, *, fail: bool) -> str:
        return _example(
            text(i),
            tuned[i]["gold"],
            base[i]["prediction"],
            tuned[i]["prediction"],
            [
                *(["both wrong"] if fail else []),
                *(["English text"] * (i >= len(questions))),
            ],
        )

    cards = [card(i, fail=False) for i in pick(tuned_right=True, count=WINS)]
    cards += [card(i, fail=True) for i in pick(tuned_right=False, count=FAILURES)]
    heading = f"{_text(label)}: tuned right and base wrong, then failures of both"
    return f'<h2>{heading}</h2><div class="grid">{"".join(cards)}</div>'


def build(
    base: list[Prediction],
    tuned: list[Prediction],
    english: Sequence[str],
    translated: Mapping[str, Sequence[str]],
    machine_made: Sequence[str],
) -> str:
    """Return the page, with an overview and one view per language.

    translated maps a language to its questions by id, else english is used.
    """
    differences = compare(base, tuned)
    for d in differences:
        if not CODE.fullmatch(d.language):
            msg = f"language {d.language!r} is not a plain code like de or zh-TW"
            raise ValueError(msg)
    out_of_range = sorted({
        p["id"] for p in shared(base, tuned)[0] if not 0 <= p["id"] < len(english)
    })
    if out_of_range:
        msg = f"question id {out_of_range[0]} has no question among {len(english)}"
        raise ValueError(msg)
    base_by, tuned_by = (
        {
            language: {p["id"]: p for p in predictions if p["language"] == language}
            for language in (d.language for d in differences)
        }
        for predictions in (base, tuned)
    )
    names = ["overview", *(d.language for d in differences)]
    tabs = "".join(
        f'<a href="#{_text(n)}">{_text(_tab(n, machine_made))}</a>' for n in names
    )
    count = f"{len(differences)} language{'' if len(differences) == 1 else 's'}"
    rules = "".join(RULE.replace("N", n) for n in names[1:])
    views = [
        "".join([
            f'<section class="view" id="{_text(d.language)}">',
            _view(
                _label(d.language, machine_made),
                base_by[d.language],
                tuned_by[d.language],
                translated.get(d.language, english),
                english,
            ),
            "</section>",
        ])
        for d in differences
    ]
    overview = (
        f'<section class="view" id="overview">'
        f"{_overview(differences, machine_made)}</section>"
    )
    return "".join([
        '<!doctype html><html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>Base against tuned</title><style>{STYLE}{rules}</style></head><body>",
        f"<header><h1>SQL from questions in {count}</h1>",
        f"<p>{INTRO.format(count=count)}</p></header>",
        f"{''.join(views)}{overview}<nav>{tabs}</nav></body></html>\n",
    ])


def _questions(path: Path) -> list[str]:
    items = json.loads(path.read_text(encoding="utf-8"))
    return [str(item["question"]) for item in items]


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
    _ = parser.add_argument(
        "--data", type=Path, default=Path(tempfile.gettempdir()) / "multispider"
    )
    _ = parser.add_argument(
        "--extra", action="append", default=[], metavar="LANG=PATH", help="a dev file"
    )
    args = parser.parse_args(argv)
    if any("=" not in x for x in args.extra):
        parser.error("--extra needs LANG=PATH")
    local = {k: Path(v) for k, _, v in (x.partition("=") for x in args.extra)}
    base, tuned = load(args.base), load(args.tuned)
    english = _questions(args.dev_json)
    languages = [
        language
        for language in dict.fromkeys(p["language"] for p in base)
        if language != "en"
    ]
    odd = [x for x in languages if not CODE.fullmatch(x)]
    if odd:
        parser.error(f"language {odd[0]!r} is not a plain code like de or zh-TW")
    unknown = [x for x in languages if x not in local and x not in LANGUAGES]
    if unknown:
        parser.error(f"no dev file for {','.join(unknown)}: add --extra LANG=PATH")
    translated = {
        language: _questions(dev_file(language, args.data, local))
        for language in languages
    }
    page = build(base, tuned, english, translated, args.machine_made)
    args.out.mkdir(parents=True, exist_ok=True)
    _ = (args.out / "index.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
