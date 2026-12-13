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
SIZE_CATEGORIES = (
    (1_000, "n<1K"),
    (10_000, "1K<n<10K"),
    (100_000, "10K<n<100K"),
    (1_000_000, "100K<n<1M"),
)
INTRO = (
    "Questions from the Spider train set in English and nine other languages, each"
    " with its gold SQL and database id. Every row of the train split is one question"
    " in one language. The `question_en` column holds the English original."
)
METHOD = (
    "A stratified sample of Spider train questions was translated by an outside"
    " translation service. Values that appear in the gold SQL were replaced by"
    " placeholders before translation and put back afterwards. A row was dropped"
    " when a value or placeholder did not survive the translation. The SQL is"
    " unchanged. Rows whose question is still the English text carry"
    " `english_fallback` true."
)
DEV_NOTE = (
    "The `dev_{language}` config holds the Spider dev questions machine-translated"
    " into {name}. It is machine-made and not checked by people. No public test set"
    " exists for this language."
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


def _size_category(count: int) -> str:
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


def _card(out: Path, dev_languages: list[str]) -> str:
    train = _counts(out / TRAIN_FILE)
    languages = sorted(
        {*train[0], *dev_languages}, key=lambda lang: (lang != "en", lang)
    )
    configs = [
        "- config_name: default",
        "  data_files:",
        "  - split: train",
        f"    path: {TRAIN_FILE}",
    ]
    body = [
        "# Multilingual Spider text-to-SQL",
        "",
        INTRO,
        "",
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
            f"## Test set {language}",
            "",
            DEV_NOTE.format(language=language, name=NAMES[language]),
            "",
            *_table(f"Dev {language}", _counts(out / path)),
            "",
        ]
    body += [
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
        "language:",
        *(f"- {language}" for language in languages),
        "task_categories:",
        "- text2text-generation",
        "size_categories:",
        f"- {_size_category(sum(train[0].values()))}",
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

    Raises ValueError when a dev database also appears in the train rows.
    """
    english = json.loads(dev_en.read_text(encoding="utf-8"))
    rows = _train_rows(examples, joined)
    shared = sorted({str(row["db_id"]) for row in rows} & db_ids_of(dev_en))
    if shared:
        msg = f"train and test sets share databases: {{'dev': {shared}}}"
        raise ValueError(msg)
    write_jsonl(out / TRAIN_FILE, rows)
    for language, path in sorted(dev_extra.items()):
        dev = json.loads(path.read_text(encoding="utf-8"))
        write_jsonl(
            out / f"data/dev_{language}.jsonl", _dev_rows(language, dev, english)
        )
    _ = (out / "README.md").write_text(
        _card(out, sorted(dev_extra)), encoding="utf-8", newline="\n"
    )
