"""Write one static HTML page showing where the tuned model beats the base model.

Usage: pilot-demo BASE_JSONL TUNED_JSONL --dev-json DEV_EN --out DIR
       [--data DIR] [--extra LANG=PATH] [--machine-made it,hi]
       [--base-name NAME] [--tuned-name NAME] [--model-url URL] [--code-url URL]
Writes DIR/index.html. Each view shows its language's questions, read like pilot.py
reads them (under --data, or from --extra LANG=PATH), matched by id. An id missing
there shows the English text, marked.
"""

import argparse
import math
import re
import statistics
import tempfile
from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import TYPE_CHECKING, cast

import sqlparse
from sqlparse.exceptions import SQLParseError

from sqlpilot.hardness import hardness
from sqlpilot.pilot import LANGUAGES, dev_file, read_dev
from sqlpilot.release import NAMES
from sqlpilot.summary import compare, load, shared

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence

    from sqlpilot.execacc import Token
    from sqlpilot.summary import Difference, Prediction

CODE = re.compile(r"[a-z]{2,3}(-[A-Za-z]{2,4})?")
BASE_NAME = "Qwen3.5-4B"
TUNED_NAME = "SQLinguist-4B"
WINS = 8
REGRESSIONS = 1
FAILURES = 2
# An identifier glued to an opening quote, such as pp"People_ID", is a decoding glitch.
GLITCH = re.compile(r"\w[\"`]\w")
NON_LATIN = re.compile(r"[\u0370-\u1fff\u2e80-\ud7ff]")
OPEN_QUOTE = r"[\"\u201c\u201e\u00ab\u2018\u300c\u300e]"
CLOSE_QUOTE = r"[\"\u201d\u201c\u00bb\u2019\u300d\u300f]"
QUOTED_LATIN = re.compile(rf"{OPEN_QUOTE}\s*[A-Za-z][\w ]*\s*{CLOSE_QUOTE}")
SQL_KEYWORDS = frozenset([
    "SELECT",
    "FROM",
    "WHERE",
    "AND",
    "OR",
    "NOT",
    "IN",
    "LIKE",
    "BETWEEN",
    "JOIN",
    "ON",
    "AS",
    "GROUP",
    "BY",
    "ORDER",
    "HAVING",
    "LIMIT",
    "DESC",
    "ASC",
    "DISTINCT",
    "UNION",
    "INTERSECT",
    "EXCEPT",
    "IS",
    "NULL",
    "COUNT",
    "SUM",
    "AVG",
    "MIN",
    "MAX",
    "CASE",
    "WHEN",
    "THEN",
    "ELSE",
    "END",
    "EXISTS",
    "INNER",
    "LEFT",
    "OUTER",
    "CROSS",
    "NATURAL",
    "CAST",
    "OFFSET",
    "ALL",
])
HARDNESS_ORDER = {
    level: k for k, level in enumerate(("medium", "hard", "easy", "extra"))
}
CLAUSE_ENDS = frozenset({
    "SELECT",
    "GROUP BY",
    "ORDER BY",
    "HAVING",
    "LIMIT",
    "UNION",
    "INTERSECT",
    "EXCEPT",
})
SOURCES = {
    **dict.fromkeys(
        ("de", "es", "fr", "ja", "zh", "vi"), "MultiSpider (human post-edited)"
    ),
    "pt": "spider-pt (machine translation plus manual revision)",
}
OWN_TRANSLATION = "Our own machine translation"
INTRO = (
    "{tuned} is {base} tuned to write SQL from questions in {count}, scored by"
    " running its SQL on the Spider databases."
)
TERMS = (
    "Base: {base} before tuning. Tuned: {tuned}. Gold: the reference SQL from"
    " Spider. A query counts as right when it returns the same rows as gold."
    " Questions in the other languages are translations of the Spider dev questions."
)
STYLE = """
:root {
  --accent: #1f5fbf; --muted: #5b6270; --line: #d5d9e0; --bad: #c00; --warn: #b26a00;
  --mono: ui-monospace, "SF Mono", Menlo, Consolas, "Liberation Mono", monospace;
}
html { font-size: 15px; }
body {
  margin: 0 auto; max-width: 72rem; padding: 0 1rem 2rem; color: #1a1a1a;
  font: 1rem/1.45 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
}
header { padding: 1rem 0 0.5rem; }
header p { margin: 0.3rem 0; }
.brand {
  display: flex; align-items: center; gap: 0.5rem; font-weight: 700;
  color: var(--accent);
}
.mark {
  background: var(--accent); color: #fff; border-radius: 0.4rem;
  padding: 0.1rem 0.45rem; font: 700 0.85rem var(--mono);
}
h1 { margin: 0.4rem 0; font-size: 1.5rem; line-height: 1.2; }
h2 { margin: 0.5rem 0; font-size: 1.15rem; }
.takeaway { font-size: 1.1rem; }
.terms, .counts, .legend { color: var(--muted); font-size: 0.9rem; }
nav {
  position: sticky; top: 0; z-index: 1; display: flex; gap: 0.25rem; padding: 0.35rem;
  background: #eef0f4; border-radius: 0.5rem; overflow-x: auto;
}
nav a {
  padding: 0.75rem 0.8rem; border-radius: 0.4rem; color: inherit;
  text-decoration: none; white-space: nowrap;
}
.view { display: none; padding: 0.5rem 0; scroll-margin-top: 4rem; }
#overview { display: block; }
.view:target { display: block; }
body:has(.view:not(#overview):target) #overview { display: none; }
nav a[href="#overview"] { background: var(--accent); color: #fff; }
body:has(.view:not(#overview):target) nav a[href="#overview"] {
  background: none; color: inherit;
}
.row {
  display: grid; grid-template-columns: 10em 1fr 10em 17em; gap: 0.4rem 0.8rem;
  align-items: center; padding: 0.4rem 0; border-top: 1px solid var(--line);
}
.row.head { font-weight: 700; border-top: 0; }
.plot { position: relative; height: 1.6rem; }
.head.plot { height: auto; }
.plot i { position: absolute; }
.plot .zero { top: 0; bottom: 0; width: 2px; margin-left: -1px; background: #444; }
.plot .whisker { top: 50%; height: 3px; margin-top: -1.5px; }
.plot .dot {
  top: 50%; width: 0.9rem; height: 0.9rem; margin: -0.45rem 0 0 -0.45rem;
  border-radius: 50%;
}
.plot .gain { background: var(--accent); }
.plot .noise { background: #8a8f98; }
.plot .loss { background: var(--bad); }
.change.noise { color: var(--muted); }
.change.noise strong { font-weight: 400; }
.grid {
  display: grid; grid-template-columns: 1fr 1fr; gap: 0.75rem; align-items: start;
}
.ex {
  border: 1px solid var(--line); border-radius: 0.5rem; padding: 0.5rem 0.7rem;
  min-width: 0;
}
.ex.fail { border-color: var(--bad); background: #fff4f4; }
.ex.broke { border-color: var(--warn); background: #fff8ec; }
.line {
  display: grid; grid-template-columns: 4.2em 1fr; gap: 0.5rem; margin: 0.2rem 0;
}
.line b { color: var(--muted); font-weight: 600; }
.sql {
  font: 0.85rem/1.4 var(--mono); white-space: pre-wrap; overflow-wrap: anywhere;
}
mark { background: #fff0a8; color: inherit; border-radius: 2px; }
.tag { display: block; font-weight: 700; color: var(--bad); }
.broke .tag { color: var(--warn); }
@media (max-width: 900px) {
  .grid { grid-template-columns: 1fr; }
  .row { grid-template-columns: 1fr 1fr; }
  .change, .plot { grid-column: 1 / -1; }
  .change { order: 1; }
  .plot { order: 2; }
}
@media (min-width: 1800px) { html { font-size: 19px; } }
"""
RULE = """
body:has(#N:target) nav a[href="#N"] { background: var(--accent); color: #fff; }
"""


@dataclass(frozen=True)
class Options:
    machine_made: Sequence[str] = ()
    base_name: str = BASE_NAME
    tuned_name: str = TUNED_NAME
    model_url: str | None = None
    code_url: str | None = None
    hardness: Sequence[str] = ()
    databases: Sequence[str] = ()


def _label(language: str, machine_made: Sequence[str]) -> str:
    name = NAMES.get(language, language)
    return f"{name} (machine-translated)" if language in machine_made else name


def _tab(name: str, machine_made: Sequence[str]) -> str:
    return "Overview" if name == "overview" else _label(name, machine_made)


def _points(value: float) -> str:
    return f"{100 * value:+.1f}"


def _text(value: str) -> str:
    return escape(value, quote=True)


def _view_heading(*, has_broken: bool) -> str:
    return (
        "what tuning fixed, one it broke, and what stayed wrong"
        if has_broken
        else "what tuning fixed and what stayed wrong"
    )


def _sources(languages: Sequence[str], machine_made: Sequence[str]) -> str:
    groups: dict[str, list[str]] = {}
    for language in languages:
        source = OWN_TRANSLATION if language in machine_made else SOURCES.get(language)
        if source is not None:
            groups.setdefault(source, []).append(NAMES.get(language, language))
    return "".join(f" {source} for {_join(names)}." for source, names in groups.items())


def _names(languages: Sequence[Difference]) -> str:
    return _join([NAMES.get(d.language, d.language) for d in languages])


def _join(names: Sequence[str]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def _kind(d: Difference) -> tuple[str, str]:
    if d.interval[0] > 0:
        return "gain", "above zero"
    if d.interval[1] < 0:
        return "loss", "below zero"
    return "noise", "within noise"


def _takeaway(differences: Sequence[Difference]) -> str:
    groups = {
        kind: [d for d in differences if _kind(d)[0] == kind]
        for kind in ("gain", "loss", "noise")
    }
    parts: list[str] = []
    if groups["gain"]:
        low, high = (
            f"{100 * f(d.difference for d in groups['gain']):.1f}" for f in (min, max)
        )
        size = low if low == high else f"{low} to {high}"
        gained = _names(groups["gain"])
        parts.append(f"Tuning adds {size} points of accuracy in {gained}.")
    if groups["loss"]:
        parts.append(f"Tuning lowers accuracy in {_names(groups['loss'])}.")
    if groups["noise"]:
        parts.append(f"The change is within noise in {_names(groups['noise'])}.")
    return " ".join(parts)


def _row(d: Difference, machine_made: Sequence[str], axis: tuple[int, int]) -> str:
    low, high = (100 * x for x in d.interval)
    kind, verdict = _kind(d)

    def at(points: float) -> str:
        return f"{100 * (points - axis[0]) / (axis[1] - axis[0]):.2f}"

    width = 100 * (high - low) / (axis[1] - axis[0])
    return "".join([
        '<div class="row">',
        f"<div>{_text(_label(d.language, machine_made))}</div>",
        '<div class="plot">',
        f'<i class="zero" style="left:{at(0)}%"></i>',
        f'<i class="whisker {kind}" style="left:{at(low)}%;width:{width:.2f}%"></i>',
        f'<i class="dot {kind}" style="left:{at(100 * d.difference)}%"></i>',
        "</div>",
        f"<div>{100 * d.first_accuracy:.1f}% to {100 * d.second_accuracy:.1f}%</div>",
        f'<div class="change {kind}"><strong>{_points(d.difference)} points</strong> ',
        f"({_points(d.interval[0])} to {_points(d.interval[1])}) {verdict}</div>",
        "</div>",
    ])


def _overview(differences: Sequence[Difference], machine_made: Sequence[str]) -> str:
    axis = (
        math.floor(100 * min(0, *(d.interval[0] for d in differences))) - 1,
        math.ceil(100 * max(0, *(d.interval[1] for d in differences))) + 1,
    )
    questions = {d.questions for d in differences}
    each = f", {questions.pop()} questions each" if len(questions) == 1 else ""
    head = "".join(
        f'<div class="head {kind}">{name}</div>'
        for kind, name in (
            ("", "language"),
            ("plot", f"change in points, axis {axis[0]:+d} to {axis[1]:+d}"),
            ("", "accuracy, base to tuned"),
            ("change", f"change in points (95% interval){each}"),
        )
    )
    rows = "".join(_row(d, machine_made, axis) for d in differences)
    return "".join([
        "<h2>Change in execution accuracy by language</h2>",
        '<p class="legend">Each dot is the gain of tuned over base on the same',
        " questions.",
        " The line is its 95% interval and the dark rule is no change.",
        " Blue means the interval is above zero, grey that it includes zero",
        " (within noise) and red that it is below zero.</p>",
        f'<div class="row head">{head}</div>{rows}',
    ])


def _word(value: str) -> str:
    return value.lower().strip("\"'`;,()")


def _norm(value: str) -> str:
    return " ".join(_word(value).split())


def _joins(upper: str) -> bool:
    return upper == "FROM" or upper.endswith("JOIN")


def _section(section: str, token: Token) -> str:
    upper = token.value.upper()
    if not str(token.ttype).startswith("Token.Keyword"):
        return section
    if _joins(upper):
        return "from"
    if upper in {"WHERE", "ON"}:
        return "filter"
    return "" if upper in CLAUSE_ENDS else section


def _is_name(token: Token) -> bool:
    kind = str(token.ttype)
    if kind.startswith("Token.Keyword"):
        return not set(token.value.upper().split()) <= SQL_KEYWORDS
    return kind.startswith("Token.Name")


def shape(sql: str) -> tuple[frozenset[str], frozenset[str]] | None:
    """Tables and names in WHERE and ON, aliases removed, or None if unparsable."""
    try:
        tokens = [
            token
            for statement in sqlparse.parse(sql)
            for token in cast("Iterator[Token]", statement.flatten())  # untyped
            if not token.is_whitespace
        ]
    except SQLParseError:
        return None
    tables: set[str] = set()
    names: set[str] = set()
    section = ""
    for k, token in enumerate(tokens):
        section = _section(section, token)
        qualifier = k + 1 < len(tokens) and tokens[k + 1].value == "."
        previous = tokens[k - 1].value.upper() if k else ""
        table = section == "from" and (_joins(previous) or previous == ",")
        quoted = table and str(token.ttype) == "Token.Literal.String.Symbol"
        if not (_is_name(token) or quoted) or qualifier:
            continue
        if table:
            tables.add(_word(token.value))
        elif section == "filter":
            names.add(_word(token.value))
    return frozenset(tables), frozenset(names)


def slip(question: str, language: str) -> bool:
    if any(mark in question for mark in (" ?", " .", " ,")):
        return True
    foreign = language in {"de", "fr"} or NON_LATIN.search(question) is not None
    return language != "en" and foreign and QUOTED_LATIN.search(question) is not None


def _bare(value: str) -> str:
    return _word(re.sub(r"^\W*[A-Za-z_]\w*\.", "", _word(value)))


def _marked(value: str, gold: str) -> str:
    known = {_bare(w) for w in gold.split()}
    return "".join(
        _text(piece)
        if piece.isspace() or _bare(piece) in known | {""}
        else f"<mark>{_text(piece)}</mark>"
        for piece in re.findall(r"\s+|\S+", value)
    )


def _line(label: str, value: str, gold: str | None = None) -> str:
    body = _text(value) if gold is None else _marked(value, gold)
    return f'<div class="line"><b>{label}</b><span class="sql">{body}</span></div>'


def _example(
    question: str, gold: str, base: str, tuned: str, tags: Sequence[str]
) -> str:
    kind = {"both wrong": " fail", "tuned broke it": " broke"}.get(
        tags[0] if tags else "", ""
    )
    tag = "".join(f'<span class="tag">{t}</span>' for t in tags)
    return (
        f'<div class="ex{kind}">{tag}'
        f'<div class="line"><b>question</b><span>{_text(question)}</span></div>'
        f"{_line('gold', gold)}{_line('base', base, gold)}{_line('tuned', tuned, gold)}"
        "</div>"
    )


def _any(_: Prediction) -> bool:
    return True


def _shapes(p: Prediction) -> tuple[tuple[frozenset[str], ...], ...] | None:
    gold, tuned = shape(p["gold"]), shape(p["prediction"])
    return None if gold is None or tuned is None else (gold, tuned)


def _same(p: Prediction) -> bool:
    pair = _shapes(p)
    return pair is not None and pair[0] == pair[1]


def _close(p: Prediction) -> bool:
    pair = _shapes(p)
    return pair is not None and pair[0][0] == pair[1][0]


def _view(
    language: str,
    label: str,
    predictions: tuple[dict[int, Prediction], dict[int, Prediction]],
    texts: tuple[Sequence[str], Sequence[str]],
    options: Options,
) -> str:
    base, tuned = predictions
    questions, english = texts
    ids = sorted(i for i in base if i in tuned)
    seen: set[tuple[str, str]] = set()

    def text(i: int) -> str:
        return questions[i] if i < len(questions) else english[i]

    def found(*, base_right: bool, tuned_right: bool) -> list[int]:
        return [
            i
            for i in ids
            if base[i]["correct"] == base_right and tuned[i]["correct"] == tuned_right
        ]

    def clean(i: int) -> bool:
        return not any(GLITCH.search(p[i]["prediction"]) for p in (base, tuned))

    def card(i: int, tag: str) -> str:
        return _example(
            text(i),
            tuned[i]["gold"],
            base[i]["prediction"],
            tuned[i]["prediction"],
            [*([tag] if tag else []), *(["English text"] * (i >= len(questions)))],
        )

    typical = statistics.median(len(text(i)) for i in ids) if ids else 0

    def pick(
        ids: list[int],
        count: int,
        tag: str,
        *,
        prefer: Callable[[Prediction], bool] = _any,
    ) -> str:
        def rank(i: int) -> tuple[bool, bool, int, float, int]:
            level = options.hardness[i] if i < len(options.hardness) else ""
            return (
                not prefer(tuned[i]),
                slip(text(i), language),
                HARDNESS_ORDER.get(level, len(HARDNESS_ORDER)),
                abs(len(text(i)) - typical),
                i,
            )

        cards: list[str] = []
        for i in sorted(filter(clean, ids), key=rank):
            keys = {("gold", _norm(tuned[i]["gold"])), ("question", _norm(text(i)))}
            if i < len(options.databases) and options.databases[i]:
                keys.add(("database", options.databases[i]))
            if len(cards) < count and not keys & seen:
                seen.update(keys)
                cards.append(card(i, tag))
        return "".join(cards)

    fixed = found(base_right=False, tuned_right=True)
    broken = found(base_right=True, tuned_right=False)
    both = found(base_right=False, tuned_right=False)
    cards = "".join([
        pick(fixed, WINS, "", prefer=_same),
        pick(broken, REGRESSIONS, "tuned broke it"),
        pick(both, FAILURES, "both wrong", prefer=_close),
    ])
    counts = (
        f"Of {len(ids)} questions, tuning fixed {len(fixed)} (tuned right, base wrong)"
        f" and broke {len(broken)} (base right, tuned wrong). Both wrong: {len(both)}."
    )
    heading = f"{label}: {_view_heading(has_broken=bool(broken))}"
    return "".join([
        f"<h2>{_text(heading)}</h2>",
        f'<p class="counts">{counts}</p><div class="grid">{cards}</div>',
    ])


def _header(differences: Sequence[Difference], options: Options) -> str:
    base, tuned = options.base_name, options.tuned_name
    count = f"{len(differences)} language{'' if len(differences) == 1 else 's'}"
    title = _text(f"{tuned} against its base, {base}")
    links = " ".join(
        f'<a href="{_text(url)}">{name}</a>'
        for name, url in (("Model", options.model_url), ("Code", options.code_url))
        if url is not None
    )
    terms = TERMS.format(tuned=tuned, base=base) + _sources(
        [d.language for d in differences], options.machine_made
    )
    return "".join([
        f'<header><div class="brand"><span class="mark">SQL</span>{_text(tuned)}</div>',
        f"<h1>{title}</h1>",
        f'<p class="takeaway"><strong>{_text(_takeaway(differences))}</strong></p>',
        f"<p>{_text(INTRO.format(tuned=tuned, base=base, count=count))}</p>",
        f'<p class="links">{links}</p>' if links else "",
        f'<p class="terms">{_text(terms)}</p>',
        "</header>",
    ])


def build(
    base: list[Prediction],
    tuned: list[Prediction],
    english: Sequence[str],
    translated: Mapping[str, Sequence[str]],
    options: Options,
) -> str:
    """Return the page, with an overview and one view per language.

    translated maps a language to its questions by id, else english is used.
    """
    machine_made = options.machine_made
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
    rules = "".join(RULE.replace("N", n) for n in names[1:])
    views = [
        "".join([
            f'<section class="view" id="{_text(d.language)}">',
            _view(
                d.language,
                _label(d.language, machine_made),
                (base_by[d.language], tuned_by[d.language]),
                (translated.get(d.language, english), english),
                options,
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
        "<title>",
        _text(f"{options.tuned_name} against its base, {options.base_name}"),
        "</title>",
        f"<style>{STYLE}{rules}</style></head><body>",
        _header(differences, options),
        f"<nav>{tabs}</nav>{overview}{''.join(views)}</body></html>\n",
    ])


def _questions(items: Sequence[Mapping[str, object]]) -> list[str]:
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
    _ = parser.add_argument("--base-name", default=BASE_NAME)
    _ = parser.add_argument("--tuned-name", default=TUNED_NAME)
    _ = parser.add_argument("--model-url")
    _ = parser.add_argument("--code-url")
    args = parser.parse_args(argv)
    if any("=" not in x for x in args.extra):
        parser.error("--extra needs LANG=PATH")
    local = {k: Path(v) for k, _, v in (x.partition("=") for x in args.extra)}
    base, tuned = load(args.base), load(args.tuned)
    items = read_dev(args.dev_json)
    english = _questions(items)
    languages = [
        language
        for language in dict.fromkeys(p["language"] for p in base)
        if language != "en"
    ]
    unknown = [x for x in languages if x not in local and x not in LANGUAGES]
    if unknown:
        parser.error(f"no dev file for {','.join(unknown)}: add --extra LANG=PATH")
    translated = {
        language: _questions(read_dev(dev_file(language, args.data, local)))
        for language in languages
    }
    try:
        page = build(
            base,
            tuned,
            english,
            translated,
            Options(
                args.machine_made,
                args.base_name,
                args.tuned_name,
                args.model_url,
                args.code_url,
                [hardness(item["sql"]) if "sql" in item else "" for item in items],
                [str(item.get("db_id", "")) for item in items],
            ),
        )
    except ValueError as error:
        parser.error(str(error))
    args.out.mkdir(parents=True, exist_ok=True)
    _ = (args.out / "index.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
