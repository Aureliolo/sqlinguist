"""Translation job file, join back with checks, and the training export.

The job file shape follows the adaption SDK (0.21.0): a JSONL upload with a join column
and a prompt column, then translate(sample_rate, languages) on the uploaded dataset.
Usage: write_job, join_translations, export_train.
"""

import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, cast

import sqlparse

from sqlpilot.pilot import SYSTEM_PROMPT, build_prompt, schema_of
from sqlpilot.spiderdata import db_path, write_jsonl

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator
    from pathlib import Path

    from sqlpilot.execacc import Token
    from sqlpilot.spiderdata import Example

LANGUAGES = ("de", "fr", "es", "ja", "zh", "vi", "it", "pt", "hi")
STRING = re.compile(r"'([^']*)'|\"([^\"]*)\"")
NUMBER = re.compile(r"(?<![A-Za-z0-9_.])[0-9]+(?:\.[0-9]+)?(?![A-Za-z0-9_])")
AUDIT_SIZE = 100
AUDIT_SEED = 0
CODE_LIKE = re.compile(r"_|\d|.[A-Z]")
LATIN_WORD = re.compile(r"[A-Za-z]+")
KANA = re.compile(r"[\u3040-\u30ff]")
CJK = re.compile(r"[\u3400-\u9fff]")
DEVANAGARI = re.compile(r"[\u0900-\u097f]")
UNSPACED = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\u0900-\u097f]")


@dataclass(frozen=True)
class Translated:
    id: int
    db_id: str
    language: str
    question_en: str
    question: str
    query: str
    hardness: str


def _row_id(example_id: int) -> str:
    return f"q{example_id}"


def write_job(
    examples: Iterable[Example], out: Path, languages: tuple[str, ...] = LANGUAGES
) -> None:
    """Write the upload (row_id, prompt) and out.params.json, the translate arguments.

    sample_rate 1.0 translates every row into every language.
    """
    write_jsonl(
        out,
        (
            {"row_id": _row_id(example.id), "prompt": example.question}
            for example in examples
        ),
    )
    params = {"sample_rate": 1.0, "languages": list(languages)}
    _ = out.with_suffix(".params.json").write_text(json.dumps(params), encoding="utf-8")


def _literals(query: str) -> tuple[list[str], list[str]]:
    strings = [first or second for first, second in STRING.findall(query)]
    numbers = cast("list[str]", NUMBER.findall(STRING.sub(" ", query)))
    return [text for text in (s.strip("%") for s in strings) if text], numbers


def _identifiers(query: str) -> set[str]:
    """Names in the query that look like code (underscore, digit or inner capital)."""
    flat = [
        token
        for token in cast(
            "Iterator[Token]",  # sqlparse is untyped
            sqlparse.parse(query)[0].flatten(),
        )
        if not token.is_whitespace
    ]
    names = {
        token.value
        for token, following in zip(flat, [*flat[1:], None], strict=True)
        if str(token.ttype).startswith("Token.Name")
        and (following is None or following.value != "(")
    }
    return {name for name in names if CODE_LIKE.search(name)}


def _ascii_digits(text: str) -> str:
    return "".join(
        str(unicodedata.digit(char)) if unicodedata.category(char) == "Nd" else char
        for char in text
    )


def _joins_word(char: str) -> bool:
    return char.isalnum() and not UNSPACED.match(char)


def _has_word(text: str, haystack: str) -> bool:
    # Unspaced scripts bound a word: "M" is not in "Männer", but is in "Mの".
    return any(
        not (match.start() and _joins_word(haystack[match.start() - 1]))
        and not (match.end() < len(haystack) and _joins_word(haystack[match.end()]))
        for match in re.finditer(re.escape(text), haystack, re.IGNORECASE)
    )


def _keeps_literals(english: str, translation: str, query: str) -> bool:
    strings, numbers = _literals(query)
    english_numbers, translated_numbers = (
        set(NUMBER.findall(_ascii_digits(english))),
        set(NUMBER.findall(_ascii_digits(translation))),
    )
    return all(
        _has_word(text, translation) for text in strings if _has_word(text, english)
    ) and all(
        number in translated_numbers for number in numbers if number in english_numbers
    )


def _untranslated(english: str, translation: str) -> bool:
    def normal(text: str) -> str:
        return " ".join(text.casefold().split())

    return not normal(translation) or normal(translation) == normal(english)


def _in_script(language: str, translation: str, query: str) -> bool:
    """Whether a ja, zh or hi prompt is mostly in its own script, kana-wise right.

    Latin words that also occur in the gold query are literals or column names the
    translation must keep, so they do not count against the script.
    """
    own = {"ja": (KANA, CJK), "zh": (CJK,), "hi": (DEVANAGARI,)}.get(language)
    if own is None:
        return True
    kept = {word.casefold() for word in LATIN_WORD.findall(query)}
    text = LATIN_WORD.sub(
        lambda match: "" if match[0].casefold() in kept else match[0], translation
    )
    letters = [char for char in text if unicodedata.category(char)[0] in "LM"]
    kana = sum(1 for char in letters if KANA.match(char))
    if (language == "ja" and not kana) or (language == "zh" and kana):
        return False
    mine = sum(1 for char in letters if any(script.match(char) for script in own))
    return mine * 2 > len(letters)


def _keeps_identifiers(english: str, translation: str, query: str) -> bool:
    return all(
        re.search(rf"(?<!\w){re.escape(name)}(?!\w)", translation)
        for name in _identifiers(query)
        if re.search(rf"(?<!\w){re.escape(name)}(?!\w)", english)
    )


def join_translations(
    examples: Iterable[Example],
    translated: Iterable[dict[str, str]],
    languages: tuple[str, ...] = LANGUAGES,
) -> tuple[list[Translated], Counter[tuple[str, str]], Counter[str]]:
    """Join the Adaption download rows to their gold SQL and check them.

    A row has original_completion (our row_id), target_language_code (the language)
    and original_prompt (the translation). Rows coded "original" are skipped.

    The database and gold query always come from the English example, never from the
    translation. A row is dropped for an unknown row_id or language, a repeat, an
    empty or unchanged prompt, a gold literal that was in the English question but not
    in the translation, or a code-like identifier that was in the English question but
    not in the translation. Drops are counted by (language, reason). A language that
    needs a script (ja, zh, hi) drops a prompt not mostly in it as
    wrong_language. The last counter holds, per language, the rows the service never
    returned.
    """
    by_id = {_row_id(example.id): example for example in examples}
    kept: list[Translated] = []
    dropped: Counter[tuple[str, str]] = Counter()
    seen: set[tuple[str, str]] = set()
    returned: defaultdict[str, set[str]] = defaultdict(set)
    for row in (r for r in translated if r.get("target_language_code") != "original"):
        language = row.get("target_language_code", "")
        row_id = row["original_completion"]
        example = by_id.get(row_id)
        if example is None:
            dropped[language, "unknown_row"] += 1
            continue
        prompt = row["original_prompt"]
        if language in languages:
            returned[language].add(row_id)
        if language not in languages:
            dropped[language, "unknown_language"] += 1
        elif (row_id, language) in seen:
            dropped[language, "duplicate"] += 1
        elif _untranslated(example.question, prompt):
            dropped[language, "untranslated"] += 1
        elif not _in_script(language, prompt, example.query):
            dropped[language, "wrong_language"] += 1
        elif not _keeps_literals(example.question, prompt, example.query):
            dropped[language, "literal_changed"] += 1
        elif not _keeps_identifiers(example.question, prompt, example.query):
            dropped[language, "identifier_translated"] += 1
        else:
            seen.add((row_id, language))
            kept.append(
                Translated(
                    example.id,
                    example.db_id,
                    language,
                    example.question,
                    prompt,
                    example.query,
                    example.hardness,
                )
            )
    missing = Counter({
        language: len(by_id) - len(returned[language]) for language in languages
    })
    return kept, dropped, +missing


def export_train(
    examples: Iterable[Example],
    joined: list[Translated],
    spider: Path,
    out_dir: Path,
) -> None:
    """Write train.jsonl (English plus joined rows) and audit-LANG.jsonl samples."""
    schemas: dict[str, str] = {}

    def record(
        example_id: int, db_id: str, language: str, question: str, query: str
    ) -> dict[str, object]:
        if db_id not in schemas:
            schemas[db_id] = schema_of(db_path(spider, db_id))
        return {
            "id": example_id,
            "db_id": db_id,
            "language": language,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_prompt(schemas[db_id], question)},
                {"role": "assistant", "content": f"```sql\n{query}\n```"},
            ],
        }

    rows = [record(e.id, e.db_id, "en", e.question, e.query) for e in examples]
    rows += [record(t.id, t.db_id, t.language, t.question, t.query) for t in joined]
    write_jsonl(out_dir / "train.jsonl", rows)
    rng = random.Random(AUDIT_SEED)  # ruff: ignore[suspicious-non-cryptographic-random-usage] - a reproducible sample, not security
    for language in sorted({t.language for t in joined}):
        rows_of = [t for t in joined if t.language == language]
        sample = rng.sample(rows_of, min(AUDIT_SIZE, len(rows_of)))
        write_jsonl(
            out_dir / f"audit-{language}.jsonl",
            (asdict(t) for t in sorted(sample, key=lambda t: t.id)),
        )
