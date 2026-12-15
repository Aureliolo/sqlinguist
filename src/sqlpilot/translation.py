"""Translation job file, join back with checks, and the training export.

The job file shape follows the adaption SDK (0.21.0): a JSONL upload with a join column
and a prompt column, then translate(sample_rate, languages) on the uploaded dataset.
Usage: write_job, join_translations, export_train.

Gold SQL literals found in a question go up as [V1], [V2] placeholders, so the service
cannot translate them, and join puts them back.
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
from sqlpilot.spiderdata import Example, db_path, write_jsonl

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping, Sequence
    from pathlib import Path

    from sqlpilot.birddata import BirdRow
    from sqlpilot.execacc import Token

LANGUAGES = ("de", "fr", "es", "ja", "zh", "vi", "it", "pt", "hi")
STRING = re.compile(r"'([^']*)'|\"([^\"]*)\"")
NUMBER = re.compile(r"(?<![A-Za-z0-9_.])[0-9]+(?:\.[0-9]+)?(?![A-Za-z0-9_])")
PLACEHOLDER = re.compile(r"\[V\d+\]")
EVIDENCE_QUOTED = re.compile(r"(?<!\w)'([^']+)'(?!\w)")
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

    sample_rate 1.0 translates every row into every language. Literals in the question
    are replaced by placeholders.
    """
    write_jsonl(
        out,
        (
            {
                "row_id": _row_id(example.id),
                "prompt": _placeholders(example.question, example.query)[0],
            }
            for example in examples
        ),
    )
    params = {"sample_rate": 1.0, "languages": list(languages)}
    _ = out.with_suffix(".params.json").write_text(json.dumps(params), encoding="utf-8")


def _literals(query: str) -> tuple[list[str], list[str]]:
    strings = [first or second for first, second in STRING.findall(query)]
    numbers = cast("list[str]", NUMBER.findall(STRING.sub(" ", query)))
    return [text for text in (s.strip("%") for s in strings) if text], numbers


def _placeholders(question: str, query: str) -> tuple[str, dict[str, str]]:
    """Swap each gold literal the question holds as a word for [Vn].

    Longest literal first, so "Clerical Staff" wins over "Staff". Only a literal the
    question holds exactly once is swapped, and not a single letter: a repeat or a
    value such as "a" is also an ordinary word, so it stays raw and the literal check
    guards it. The map gives each placeholder the text as written.
    """
    strings, numbers = _literals(query)
    by_case = {text.casefold(): text for text in [*strings, *numbers]}
    found = sorted(
        (
            text
            for text in by_case.values()
            if (len(text) > 1 or text.isdigit())
            and len(
                re.findall(
                    rf"(?<![\w.]){re.escape(text)}(?!\w|\.\d)",
                    question,
                    re.IGNORECASE,
                )
            )
            == 1
        ),
        key=len,
        reverse=True,
    )
    if not found:
        return question, {}
    names = {text.casefold(): f"[V{n}]" for n, text in enumerate(found, 1)}
    originals: dict[str, str] = {}

    def swap(match: re.Match[str]) -> str:
        name = names[match["value"].casefold()]
        _ = originals.setdefault(name, match["value"])
        return name

    alternatives = "|".join(re.escape(text) for text in found)
    pattern = rf"(?<![\w.])(?P<value>{alternatives})(?!\w|\.\d)"
    return re.sub(pattern, swap, question, flags=re.IGNORECASE), originals


def _restore(text: str, originals: dict[str, str]) -> str:
    return PLACEHOLDER.sub(lambda match: originals.get(match[0], match[0]), text)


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


def _content_fault(
    example: Example, language: str, prompt: str, restored: str
) -> str | None:
    """Return the first reason a translation is unusable, or None.

    prompt is the upload text back from the service, restored the same with the
    placeholders put back.
    """
    if set(PLACEHOLDER.findall(prompt)) != set(
        _placeholders(example.question, example.query)[1]
    ):
        return "placeholder_lost"
    if _untranslated(example.question, restored):
        return "untranslated"
    if not _in_script(language, restored, example.query):
        return "wrong_language"
    if not _keeps_literals(example.question, restored, example.query):
        return "literal_changed"
    if not _keeps_identifiers(example.question, restored, example.query):
        return "identifier_translated"
    return None


def _base_language(code: str | None) -> str | None:
    """Read zh-Hans or pt-BR as zh or pt: the service adds script and region."""
    return None if code is None else code.split("-")[0].lower()


def join_translations(
    examples: Iterable[Example],
    translated: Sequence[Mapping[str, str | None]],
    languages: tuple[str, ...] = LANGUAGES,
) -> tuple[list[Translated], Counter[tuple[str, str]], Counter[str]]:
    """Join the Adaption download rows to their gold SQL and check them.

    A row has original_completion (our row_id), target_language_code (the language)
    and original_prompt (the translation). Rows coded "original" hold the uploaded
    text: a translation whose upload differs from the prompt rebuilt today is dropped
    as upload_mismatch, one with no original row as original_missing.

    The database and gold query always come from the English example, never from the
    translation. A row is dropped for an unknown row_id or language, a repeat, an
    empty or unchanged prompt, a gold literal that was in the English question but not
    in the translation, or a code-like identifier that was in the English question but
    not in the translation. Drops are counted by (language, reason). A language that
    needs a script (ja, zh, hi) drops a prompt not mostly in it as
    wrong_language. A null prompt or language is dropped as missing_value. A prompt
    that lost a placeholder or holds an unknown one is dropped as placeholder_lost,
    otherwise the placeholders are put back before the other checks. The last counter
    holds, per language, the rows the service never returned.
    """
    by_id = {_row_id(example.id): example for example in examples}
    kept: list[Translated] = []
    dropped: Counter[tuple[str, str]] = Counter()
    seen: set[tuple[str, str]] = set()
    returned: defaultdict[str, set[str]] = defaultdict(set)
    uploaded = {
        row["original_completion"]: row["original_prompt"]
        for row in translated
        if row.get("target_language_code") == "original"
    }
    for row in (r for r in translated if r.get("target_language_code") != "original"):
        language = _base_language(row.get("target_language_code"))
        row_id = row["original_completion"] or ""
        example = by_id.get(row_id)
        if example is None:
            dropped[language or "", "unknown_row"] += 1
            continue
        if language in languages:
            returned[language].add(row_id)
        prompt = row["original_prompt"]
        if prompt is None or language is None:
            dropped[language or "", "missing_value"] += 1
            continue
        sent, mapping = _placeholders(example.question, example.query)
        restored = _restore(prompt, mapping)
        if row_id not in uploaded:
            dropped[language, "original_missing"] += 1
        elif uploaded[row_id] != sent:
            dropped[language, "upload_mismatch"] += 1
        elif language not in languages:
            dropped[language, "unknown_language"] += 1
        elif (row_id, language) in seen:
            dropped[language, "duplicate"] += 1
        elif (
            reason := _content_fault(example, language, prompt, restored)
        ) is not None:
            dropped[language, reason] += 1
        else:
            seen.add((row_id, language))
            kept.append(
                Translated(
                    example.id,
                    example.db_id,
                    language,
                    example.question,
                    restored,
                    example.query,
                    example.hardness,
                )
            )
    missing = Counter({
        language: len(by_id) - len(returned[language]) for language in languages
    })
    return kept, dropped, +missing


def bird_examples(rows: Iterable[BirdRow]) -> list[Example]:
    """Rows for write_job and join_translations, with hint literals masked too.

    The quoted values of the hint are appended to the query text, so the existing
    masking and literal checks cover them. The hint itself never goes up.
    """
    return [
        Example(
            row.index,
            row.db_id,
            row.question,
            "".join([
                row.query,
                *(f" '{v}'" for v in EVIDENCE_QUOTED.findall(row.evidence)),
            ]),
            row.hardness,
        )
        for row in rows
    ]


def join_bird(
    rows: Iterable[BirdRow],
    translated: Sequence[Mapping[str, str | None]],
    languages: tuple[str, ...] = LANGUAGES,
) -> tuple[list[dict[str, object]], Counter[tuple[str, str]], Counter[str]]:
    """Join like join_translations, then give each row its real SQL and English hint."""
    rows = list(rows)
    by_index = {row.index: row for row in rows}
    kept, dropped, missing = join_translations(
        bird_examples(rows), translated, languages
    )
    return (
        [
            {
                "db_id": row.db_id,
                "question": row.question,
                "evidence": by_index[row.id].evidence,
                "SQL": by_index[row.id].query,
                "language": row.language,
                "source_index": row.id,
                "question_en": row.question_en,
            }
            for row in kept
        ],
        dropped,
        missing,
    )


def export_train(
    examples: Iterable[Example],
    joined: list[Translated],
    spider: Path,
    out_dir: Path,
    holdout_dbs: int = 0,
) -> None:
    """Write train.jsonl, train-raw.jsonl, holdout-raw.jsonl and audit-LANG.jsonl.

    train-raw.jsonl is for an upload that takes one prompt and one completion: the
    prompt is the system text, a blank line, then the eval's user message. The rows of
    holdout_dbs databases, chosen by a fixed seed, go to holdout-raw.jsonl only.
    """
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
    rng = random.Random(AUDIT_SEED)  # ruff: ignore[suspicious-non-cryptographic-random-usage] - a reproducible sample, not security
    held = set(rng.sample(sorted({str(r["db_id"]) for r in rows}), holdout_dbs))
    train = [row for row in rows if row["db_id"] not in held]
    write_jsonl(out_dir / "train.jsonl", train)

    def raw(row: dict[str, object]) -> dict[str, object]:
        _, user, assistant = cast("list[dict[str, str]]", row["messages"])
        return {
            "id": row["id"],
            "language": row["language"],
            "prompt": f"{SYSTEM_PROMPT}\n\n{user['content']}",
            "completion": assistant["content"],
        }

    write_jsonl(out_dir / "train-raw.jsonl", map(raw, train))
    if held:
        write_jsonl(
            out_dir / "holdout-raw.jsonl",
            (raw(row) for row in rows if row["db_id"] in held),
        )
    for language in sorted({t.language for t in joined}):
        rows_of = [t for t in joined if t.language == language]
        sample = rng.sample(rows_of, min(AUDIT_SIZE, len(rows_of)))
        write_jsonl(
            out_dir / f"audit-{language}.jsonl",
            (asdict(t) for t in sorted(sample, key=lambda t: t.id)),
        )
