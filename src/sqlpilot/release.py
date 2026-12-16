"""Hugging Face dataset folder: multilingual train split plus it and hi dev sets.

Usage: write_release(examples, joined, dev_en, dev_extra, out). The card's counts
are read back from the written files, never passed in.
"""

import json
from collections import Counter
from typing import TYPE_CHECKING, Any

from sqlpilot.spiderdata import db_ids_of, write_jsonl
from sqlpilot.translation import LANGUAGES, Translated

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

    from sqlpilot.spiderdata import Example

TRAIN_FILE = "data/train.jsonl"
NAMES = {
    "en": "English",
    "de": "German",
    "fr": "French",
    "es": "Spanish",
    "ja": "Japanese",
    "zh": "Chinese",
    "vi": "Vietnamese",
    "it": "Italian",
    "pt": "Portuguese",
    "hi": "Hindi",
}
DEV_NAMES = {**NAMES, "hi": "Hindi (Devanagari)"}
SIZE_CATEGORIES = (
    (1_000, "n<1K"),
    (10_000, "1K<n<10K"),
    (100_000, "10K<n<100K"),
    (1_000_000, "100K<n<1M"),
)
INTRO = (
    "Questions from the Spider train set in English and {others} other languages,"
    " each with its gold SQL and database id. Every row of the train split is one"
    " question in one language. The `question_en` column holds the English original."
)
METHOD = (
    "A stratified sample of Spider train questions was translated by"
    " Adaption's Adaptive Data. A value in the gold SQL (a quoted string or a number of"
    " more than one letter or digit) that the question holds exactly once as a whole"
    " word was replaced by a placeholder before translation and put back afterwards."
    " Other values stayed in the text. A translation was dropped when it had no"
    " matching upload row, repeated an earlier row, lost or invented a placeholder,"
    " left the question unchanged or empty, was mostly in the wrong script (Japanese,"
    " Chinese and Hindi only), lost a gold SQL value from the English question, or"
    " lost a code-like identifier (with an underscore, a digit or an inner capital)"
    " from it. The SQL is unchanged. Rows whose question is still the English text"
    " carry `english_fallback` true."
)
DEV_NOTE = (
    "The `dev_{language}` config holds the Spider dev questions machine-translated"
    " into {name}. It is not checked by people. No public"
    " Spider-style set exists for this language."
)
_TITLE = (
    "Spider: A Large-Scale Human-Labeled Dataset for Complex and Cross-Domain"
    " Semantic Parsing and Text-to-{SQL} Task"
)
_AUTHORS = (
    "Yu, Tao and Zhang, Rui and Yang, Kai and Yasunaga, Michihiro and Wang, Dongxu"
    " and Li, Zifan and Ma, James and Li, Irene and Yao, Qingning and Roman, Shanelle"
    " and Zhang, Zilin and Radev, Dragomir"
)
_BOOK = (
    "Proceedings of the 2018 Conference on Empirical Methods in Natural Language"
    " Processing"
)
CITATION = "\n".join((
    "@inproceedings{yu-etal-2018-spider,",
    f'    title = "{_TITLE}",',
    f'    author = "{_AUTHORS}",',
    f'    booktitle = "{_BOOK}",',
    '    year = "2018",',
    '    publisher = "Association for Computational Linguistics",',
    '    url = "https://aclanthology.org/D18-1425",',
    "}",
))


def _same(first: str, second: str) -> bool:
    return " ".join(first.casefold().split()) == " ".join(second.casefold().split())


def size_category(count: int) -> str:
    return next((name for limit, name in SIZE_CATEGORIES if count < limit), "n>1M")


def _dev_rows(
    language: str, dev: list[dict[str, Any]], dev_en: list[dict[str, Any]]
) -> list[dict[str, object]]:
    if len(dev) != len(dev_en):
        msg = (
            f"dev {language} has {len(dev)} items but the English dev has {len(dev_en)}"
        )
        raise ValueError(msg)
    rows: list[dict[str, object]] = []
    for index, (item, english) in enumerate(zip(dev, dev_en, strict=True)):
        if item["db_id"] != english["db_id"] or item["query"] != english["query"]:
            msg = f"dev {language} item {index} does not line up with the English dev"
            raise ValueError(msg)
        rows.append(
            _row(
                Translated(
                    index,
                    item["db_id"],
                    language,
                    english["question"],
                    item["question"],
                    item["query"],
                    "",
                )
            )
        )
    return rows


def _row(t: Translated) -> dict[str, object]:
    return {
        "id": t.id,
        "language": t.language,
        "question": t.question,
        "question_en": t.question_en,
        "query": t.query,
        "db_id": t.db_id,
        "english_fallback": t.language != "en" and _same(t.question, t.question_en),
    }


def _train_rows(
    examples: Iterable[Example], joined: Iterable[Translated]
) -> list[dict[str, object]]:
    order = {language: place for place, language in enumerate(("en", *LANGUAGES))}
    english = (
        Translated(e.id, e.db_id, "en", e.question, e.question, e.query, e.hardness)
        for e in examples
    )
    rows = [_row(t) for t in (*english, *joined)]
    return sorted(
        rows, key=lambda row: (int(str(row["id"])), order[str(row["language"])])
    )


def _counts(path: Path) -> tuple[Counter[str], Counter[str]]:
    total: Counter[str] = Counter()
    fallback: Counter[str] = Counter()
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        total[row["language"]] += 1
        fallback[row["language"]] += bool(row["english_fallback"])
    return total, fallback


def _table(title: str, counts: tuple[Counter[str], Counter[str]]) -> list[str]:
    total, fallback = counts
    lines = [f"| {title} | rows | English fallback |", "| --- | --- | --- |"]
    lines += [
        f"| {NAMES[language]} ({language}) | {total[language]} | {fallback[language]} |"
        for language in sorted(total, key=lambda lang: (lang != "en", lang))
    ]
    return lines


SOURCE_IDS = ("xlangai/spider",)


def sections(
    out: Path, dev_languages: list[str]
) -> tuple[list[str], list[str], list[str], int]:
    """Return the config lines, body lines, languages and train rows so far."""
    train = _counts(out / TRAIN_FILE)
    languages = sorted(
        {*train[0], *dev_languages}, key=lambda lang: (lang != "en", lang)
    )
    configs: list[str] = [
        "- config_name: default",
        "  data_files:",
        "  - split: train",
        f"    path: {TRAIN_FILE}",
    ]
    body: list[str] = [
        "## How it was made",
        "",
        METHOD,
        "",
        *_table("Train", train),
        "",
    ]
    for language in dev_languages:
        path = f"data/dev_{language}.jsonl"
        configs += [
            f"- config_name: dev_{language}",
            "  data_files:",
            "  - split: test",
            f"    path: {path}",
        ]
        body += [
            f"## Test set {DEV_NAMES[language]}",
            "",
            DEV_NOTE.format(language=language, name=DEV_NAMES[language]),
            "",
            *_table(f"Dev {DEV_NAMES[language]}", _counts(out / path)),
            "",
        ]
    return configs, body, languages, sum(train[0].values())


def _card(out: Path, dev_languages: list[str]) -> str:
    configs, body, languages, rows = sections(out, dev_languages)
    others = len(_counts(out / TRAIN_FILE)[0]) - 1
    body = [
        "# Multilingual Spider text-to-SQL",
        "",
        INTRO.format(others=others),
        "",
        *body,
        "## Databases",
        "",
        "The SQLite databases are not included. Get them from the Spider release.",
        "No dev database appears in the train split.",
        "",
        "## License and citation",
        "",
        "Spider is released under CC BY-SA 4.0, and so is this set.",
        "",
        "```",
        CITATION,
        "```",
        "",
    ]
    front = [
        "---",
        "license: cc-by-sa-4.0",
        "pretty_name: Multilingual Spider text-to-SQL",
        "tags:",
        "- text-to-sql",
        "- sql",
        "- multilingual",
        "multilinguality:",
        "- multilingual",
        "source_datasets:",
        *(f"- {x}" for x in SOURCE_IDS),
        "language:",
        *(f"- {language}" for language in languages),
        "task_categories:",
        "- table-question-answering",
        "- text-generation",
        "size_categories:",
        f"- {size_category(rows)}",
        "configs:",
        *configs,
        "---",
        "",
    ]
    return "\n".join([*front, *body])


def write_release(
    examples: list[Example],
    joined: list[Translated],
    dev_en: Path,
    dev_extra: dict[str, Path],
    out: Path,
) -> None:
    """Write data/train.jsonl, data/dev_LANG.jsonl and README.md under out.

    Raises ValueError for a dev language outside NAMES or en, or when a dev database
    also appears in the train rows. Nothing is written then. The data folder is
    cleared first, so no file from an earlier run stays.
    """
    unknown = sorted(code for code in dev_extra if code not in NAMES or code == "en")
    if unknown:
        msg = f"unknown dev language: {', '.join(unknown)}"
        raise ValueError(msg)
    english = json.loads(dev_en.read_text(encoding="utf-8"))
    rows = _train_rows(examples, joined)
    shared = sorted({str(row["db_id"]) for row in rows} & db_ids_of(dev_en))
    if shared:
        msg = f"train and test sets share databases: {{'dev': {shared}}}"
        raise ValueError(msg)
    dev_rows = {
        language: _dev_rows(
            language, json.loads(path.read_text(encoding="utf-8")), english
        )
        for language, path in sorted(dev_extra.items())
    }
    for old in (out / "data").glob("dev_*.jsonl"):
        old.unlink()
    write_jsonl(out / TRAIN_FILE, rows)
    for language, dev in dev_rows.items():
        write_jsonl(out / f"data/dev_{language}.jsonl", dev)
    _ = (out / "README.md").write_text(
        _card(out, sorted(dev_extra)), encoding="utf-8", newline="\n"
    )
