"""Write one static HTML page showing where the tuned model beats the base model.

Usage: pilot-demo BASE_JSONL TUNED_JSONL --dev-json DEV_EN --out DIR
       [--data DIR] [--extra LANG=PATH] [--machine-made it,hi]
Writes DIR/index.html. Each view shows its language's questions, read like pilot.py
reads them (under --data, or from --extra LANG=PATH), matched by id. An id missing
there shows the English text, marked.
"""

import argparse
import json
import tempfile
from html import escape
from pathlib import Path
from typing import TYPE_CHECKING

from sqlpilot.pilot import LANGUAGES, dev_file
from sqlpilot.summary import compare, load, shared

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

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
    language: str,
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
    heading = f"{_text(language)}: tuned right and base wrong, then failures of both"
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
            _view(
                d.language,
                base_by[d.language],
                tuned_by[d.language],
                translated.get(d.language, english),
                english,
            ),
            "</section>",
        ])
        for n, d in enumerate(differences, start=1)
    )
    return "".join([
        '<!doctype html><html lang="en"><head><meta charset="utf-8">',
        f"<title>Base against tuned</title><style>{STYLE}{rules}</style></head><body>",
        f"{radios}<nav>{tabs}</nav>{''.join(views)}</body></html>\n",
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
