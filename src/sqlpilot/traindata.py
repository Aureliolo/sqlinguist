"""The v2 training data: sources, filters, token cap, decontamination and export.

Usage: build(options) writes train-raw.jsonl (prompt, completion) and manifest.jsonl
(one line per training row, same order) and returns the report counts.

The SynSQL file is a JSON array too large to load, so it is streamed. Only its first
synsql_prefix rows are read, and a seeded reservoir per difficulty keeps twice the
wanted rows. After the filters each difficulty is cut to its share of the mix.
"""

import json
import math
import random
import re
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from itertools import islice
from typing import TYPE_CHECKING, Any

from tokenizers import Tokenizer

from sqlpilot.execacc import open_readonly
from sqlpilot.pilot import SYSTEM_PROMPTS, build_prompt, quote, schema_of
from sqlpilot.spiderdata import (
    QUERY_TIMEOUT_SECONDS,
    Example,
    db_path,
    gold_fault,
    read_jsonl,
    select,
    write_jsonl,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator
    from pathlib import Path

VERSION = "v2"
CAPS = {"spider": 8192, "bird": 8192, "synsql": 4096}
LICENCES = {"spider": "CC BY-SA 4.0", "bird": "CC BY-SA 4.0", "synsql": "Apache-2.0"}
SYNSQL_MIX = {"Simple": 0.2, "Moderate": 0.4, "Complex": 0.3, "Highly Complex": 0.1}
OVERSAMPLE = 4
JACCARD = 0.9
NEIGHBOURS = 2
CHUNK_CHARS = 1 << 24
COUNT_BATCH = 256
CHARS_PER_TOKEN = 3
WORKERS = 6  # SQLite releases the GIL, and few workers keep the 5 s clock fair
SEED = 0


@dataclass(frozen=True)
class Row:
    source: str
    language: str
    db_id: str
    db: Path
    question: str
    hint: str
    sql: str
    question_en: str = ""
    difficulty: str = ""


@dataclass(frozen=True)
class Options:
    out_dir: Path
    spider: Path
    spider_joined: Path
    spider_english: Path
    bird: Path
    bird_db: Path
    synsql: Path
    synsql_db: Path
    spider_dev: Path
    bird_dev: Path
    bird_translated: Path | None = None
    tokenizer: Path | None = None
    per_language: int | None = None
    synsql_count: int = 10_000
    synsql_prefix: int = 300_000
    seed: int = SEED


@dataclass
class Report:
    loaded: Counter[str] = field(default_factory=Counter[str])
    dropped: Counter[str] = field(default_factory=Counter[str])
    kept: Counter[tuple[str, str]] = field(default_factory=Counter[tuple[str, str]])
    tokens: Counter[tuple[str, str]] = field(default_factory=Counter[tuple[str, str]])
    counter: str = ""
    trimmed: int = 0

    def lines(self) -> list[str]:
        out = [
            f"token counter: {self.counter}",
            "loaded: " + json.dumps(self.loaded),
            f"bird schemas trimmed: {self.trimmed}",
        ]
        out.extend([
            "dropped: " + json.dumps(dict(sorted(self.dropped.items()))),
            "source language rows tokens",
        ])
        out.extend(
            f"{source} {language} {rows} {self.tokens[source, language]}"
            for (source, language), rows in sorted(self.kept.items())
        )
        out.append(f"total {sum(self.kept.values())} {sum(self.tokens.values())}")
        return out


def flat_db_path(root: Path, db_id: str) -> Path:
    return root / db_id / f"{db_id}.sqlite"


def normal(text: str) -> str:
    folded = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(str(word) for word in re.findall(r"\w+", folded))


def completion_of(sql: str) -> str:
    return f"```sql\n{sql}\n```"


def training_prompt(schema: str, row: Row) -> str:
    """Join system text, a blank line and the user turn, as a single-turn scorer."""
    return (
        f"{SYSTEM_PROMPTS[VERSION]}\n\n{build_prompt(schema, row.question, row.hint)}"
    )


def iter_json_array(path: Path) -> Iterator[dict[str, Any]]:
    """Stream the items of a top-level JSON array, never holding the file.

    Yields:
        Each item once its closing brace has been read.

    """
    decoder = json.JSONDecoder()
    buffer, pos, opened = "", 0, False
    with path.open(encoding="utf-8") as file:
        while chunk := file.read(CHUNK_CHARS):
            buffer = buffer[pos:] + chunk
            pos = 0
            if not opened:
                buffer = buffer.lstrip()[1:]
                opened = True
            while True:
                while pos < len(buffer) and buffer[pos] in " \t\r\n,":
                    pos += 1
                if pos >= len(buffer) or buffer[pos] == "]":
                    break
                try:
                    item, pos = decoder.raw_decode(buffer, pos)
                except json.JSONDecodeError:
                    break
                yield item


def sample_synsql(
    path: Path, count: int, prefix: int, seed: int
) -> list[dict[str, str]]:
    """Reservoir-sample OVERSAMPLE times the mix from the first prefix rows."""
    rng = random.Random(seed)  # ruff: ignore[suspicious-non-cryptographic-random-usage] - a reproducible sample, not security
    wanted = {
        name: round(count * share) * OVERSAMPLE for name, share in SYNSQL_MIX.items()
    }
    pools: dict[str, list[dict[str, str]]] = {name: [] for name in SYNSQL_MIX}
    seen: Counter[str] = Counter()
    for item in islice(iter_json_array(path), prefix):
        kind = item["sql_complexity"]
        if kind not in pools:
            continue
        seen[kind] += 1
        slim = {
            key: item[key]
            for key in (
                "db_id",
                "sql_complexity",
                "question",
                "external_knowledge",
                "sql",
            )
        }
        if len(pools[kind]) < wanted[kind]:
            pools[kind].append(slim)
        elif (slot := rng.randrange(seen[kind])) < wanted[kind]:
            pools[kind][slot] = slim
    return [item for kind in SYNSQL_MIX for item in pools[kind]]


def load_spider(options: Options) -> list[Row]:
    english = [
        Row(
            "spider", "en", e["db_id"], db_path(options.spider, e["db_id"]),
            e["question"], "", e["query"], e["question"],
        )
        for e in read_jsonl(options.spider_english)
    ]  # fmt: skip
    joined = read_jsonl(options.spider_joined)
    by_language: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in joined:
        by_language[row["language"]].append(row)
    kept: list[dict[str, Any]] = []
    for language in sorted(by_language):
        rows = by_language[language]
        if options.per_language is not None:
            examples = [
                Example(r["id"], r["db_id"], r["question"], r["query"], r["hardness"])
                for r in rows
            ]
            chosen = {
                e.id for e in select(examples, options.per_language, options.seed)
            }
            rows = [r for r in rows if r["id"] in chosen]
        kept.extend(rows)
    return english + [
        Row(
            "spider", r["language"], r["db_id"], db_path(options.spider, r["db_id"]),
            r["question"], "", r["query"], r["question_en"],
        )
        for r in kept
    ]  # fmt: skip


def load_bird(path: Path, db_root: Path) -> list[Row]:
    """Read BIRD rows. A translated file adds language, an English evidence stays."""
    return [
        Row(
            "bird", r.get("language", "en"), r["db_id"],
            flat_db_path(db_root, r["db_id"]), r["question"], r["evidence"], r["SQL"],
        )
        for r in read_jsonl(path)
    ]  # fmt: skip


def load_synsql(options: Options) -> list[Row]:
    return [
        Row(
            "synsql", "en", i["db_id"], flat_db_path(options.synsql_db, i["db_id"]),
            i["question"], i["external_knowledge"] or "", i["sql"], i["question"],
            i["sql_complexity"],
        )
        for i in sample_synsql(
            options.synsql, options.synsql_count, options.synsql_prefix, options.seed
        )
    ]  # fmt: skip


def _tokens(text: str) -> frozenset[str]:
    return frozenset(normal(text).split())


class DevQuestions:
    """Dev questions, searched for an exact normalised match or Jaccard >= 0.9.

    The candidates come from a prefix filter on a shared rarest-first token order, which
    finds every pair at or above the threshold.
    """

    def __init__(self, questions: Iterable[str]) -> None:
        super().__init__()
        self._exact = {normal(q) for q in questions}
        sets = {tokens for q in self._exact if (tokens := _tokens(q))}
        frequency: Counter[str] = Counter(t for s in sets for t in s)
        self._frequency = frequency
        self._index: defaultdict[str, list[frozenset[str]]] = defaultdict(list)
        for tokens in sets:
            for token in self._prefix(tokens):
                self._index[token].append(tokens)

    def _prefix(self, tokens: frozenset[str]) -> list[str]:
        ordered = sorted(tokens, key=lambda t: (self._frequency[t], t))
        return ordered[: len(ordered) - math.ceil(JACCARD * len(ordered)) + 1]

    def match(self, question: str) -> str | None:
        """Return "exact" or "near" for a contaminated question, else None."""
        text = normal(question)
        if text in self._exact:
            return "exact"
        tokens = frozenset(text.split())
        for token in self._prefix(tokens):
            for other in self._index.get(token, ()):
                if len(tokens & other) / len(tokens | other) >= JACCARD:
                    return "near"
        return None


def dev_questions(path: Path) -> list[str]:
    return [item["question"] for item in json.loads(path.read_text(encoding="utf-8"))]


def dev_databases(path: Path) -> set[str]:
    return {item["db_id"] for item in json.loads(path.read_text(encoding="utf-8"))}


def _contamination(row: Row, dev: DevQuestions) -> str | None:
    for question in (row.question, row.question_en):
        if question and (verdict := dev.match(question)) is not None:
            return verdict
    return None


def decontaminate(
    rows: Iterable[Row], spider_dev: Path, bird_dev: Path, report: Report
) -> list[Row]:
    """Drop rows on a BIRD dev database or with a question like a dev one."""
    banned = dev_databases(bird_dev)
    dev = DevQuestions([*dev_questions(spider_dev), *dev_questions(bird_dev)])
    kept: list[Row] = []
    for row in rows:
        if row.db_id in banned:
            report.dropped[f"bird_dev_database/{row.source}"] += 1
        elif (verdict := _contamination(row, dev)) is not None:
            report.dropped[f"dev_question_{verdict}/{row.source}"] += 1
        else:
            kept.append(row)
    return kept


def _gold_fault(key: tuple[Path, str]) -> str | None:
    return gold_fault(key[0], key[1], QUERY_TIMEOUT_SECONDS)


def arctic_filter(rows: Iterable[Row], report: Report) -> list[Row]:
    """Keep rows whose gold SQL runs under 5 s and returns something, once per query."""
    present: list[Row] = []
    for row in rows:
        if row.db.exists():
            present.append(row)
        else:
            report.dropped[f"missing_database/{row.source}"] += 1
    keys = list(dict.fromkeys((row.db, row.sql) for row in present))
    with ThreadPoolExecutor(WORKERS) as pool:
        faults = dict(zip(keys, pool.map(_gold_fault, keys), strict=True))
    kept: list[Row] = []
    for row in present:
        if (fault := faults[row.db, row.sql]) is None:
            kept.append(row)
        else:
            report.dropped[f"gold_{fault}/{row.source}"] += 1
    return kept


def trim_tables(db: Path, sql: str) -> set[str]:
    """Tables the gold SQL names plus up to NEIGHBOURS foreign-key neighbours."""
    connection = open_readonly(db)
    try:
        listing = connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        )
        names: list[str] = [str(row[0]) for row in listing]
        used = {
            name
            for name in names
            if re.search(rf"(?<!\w){re.escape(name)}(?!\w)", sql, re.IGNORECASE)
        }
        linked: set[str] = set()
        for name in names:
            keys = connection.execute(f"PRAGMA foreign_key_list({quote(name)})")
            for target in {str(key[2]) for key in keys}:
                if name in used and target not in used:
                    linked.add(target)
                elif name not in used and target in used:
                    linked.add(name)
    finally:
        connection.close()
    return used | set(sorted(linked & set(names))[:NEIGHBOURS])


def make_counter(
    tokenizer: Path | None,
) -> tuple[Callable[[list[str]], list[int]], str]:
    """Count with the Qwen3.5 tokenizer file, or estimate at 3 characters a token."""
    if tokenizer is None:
        return (
            lambda texts: [math.ceil(len(t) / CHARS_PER_TOKEN) for t in texts],
            f"estimate, {CHARS_PER_TOKEN} characters per token",
        )
    loaded = Tokenizer.from_file(str(tokenizer))

    def count(texts: list[str]) -> list[int]:
        return [
            len(e.ids)
            for start in range(0, len(texts), COUNT_BATCH)
            for e in loaded.encode_batch(
                texts[start : start + COUNT_BATCH], add_special_tokens=False
            )
        ]

    return count, "Qwen3.5-4B tokenizer"


def cap_tokens(
    rows: list[Row], count: Callable[[list[str]], list[int]], report: Report
) -> list[tuple[Row, str, int]]:
    """Build each prompt, trimming an over-long BIRD schema, and drop rows over the cap.

    The cap holds the prompt and the completion together.

    Returns (row, prompt, prompt tokens). A trimmed BIRD prompt is for training only.
    """
    schemas: dict[Path, str] = {}

    def full(row: Row) -> str:
        if row.db not in schemas:
            schemas[row.db] = schema_of(row.db, VERSION)
        return training_prompt(schemas[row.db], row)

    def answers(batch: list[Row]) -> list[int]:
        return count([completion_of(row.sql) for row in batch])

    prompts = [full(row) for row in rows]
    sizes = count(prompts)
    kept: list[tuple[Row, str, int]] = []
    retry: list[Row] = []
    for row, prompt, size, answer in zip(
        rows, prompts, sizes, answers(rows), strict=True
    ):
        if size + answer <= CAPS[row.source]:
            kept.append((row, prompt, size))
        elif row.source == "bird":
            retry.append(row)
        else:
            report.dropped[f"over_token_cap/{row.source}"] += 1
    trimmed = [
        training_prompt(schema_of(r.db, VERSION, trim_tables(r.db, r.sql)), r)
        for r in retry
    ]
    for row, prompt, size, answer in zip(
        retry, trimmed, count(trimmed), answers(retry), strict=True
    ):
        if size + answer <= CAPS[row.source]:
            kept.append((row, prompt, size))
            report.trimmed += 1
        else:
            report.dropped["over_token_cap/bird"] += 1
    return kept


def cut_to_mix(
    rows: list[tuple[Row, str, int]], count: int, report: Report
) -> list[tuple[Row, str, int]]:
    """Cut SynSQL to its difficulty shares, in the sampled order."""
    quota = {name: round(count * share) for name, share in SYNSQL_MIX.items()}
    taken: Counter[str] = Counter()
    kept: list[tuple[Row, str, int]] = []
    for item in rows:
        row = item[0]
        if row.source != "synsql":
            kept.append(item)
        elif taken[row.difficulty] < quota[row.difficulty]:
            taken[row.difficulty] += 1
            kept.append(item)
        else:
            report.dropped["not_sampled/synsql"] += 1
    return kept


def build(options: Options) -> Report:
    report = Report()
    rows = [
        *load_spider(options),
        *load_bird(options.bird, options.bird_db),
        *(
            load_bird(options.bird_translated, options.bird_db)
            if options.bird_translated
            else []
        ),
        *load_synsql(options),
    ]
    report.loaded.update(row.source for row in rows)
    rows = decontaminate(rows, options.spider_dev, options.bird_dev, report)
    rows = arctic_filter(rows, report)
    for source in LICENCES:
        lost = report.dropped[f"missing_database/{source}"]
        if not report.loaded[source] or lost * 2 > report.loaded[source]:
            message = f"{source}: {lost} of {report.loaded[source]} rows lack a db"
            raise ValueError(message)
    count, report.counter = make_counter(options.tokenizer)
    built = cut_to_mix(cap_tokens(rows, count, report), options.synsql_count, report)
    random.Random(options.seed).shuffle(built)  # ruff: ignore[suspicious-non-cryptographic-random-usage] - a reproducible order, not security
    completions = [completion_of(row.sql) for row, _, _ in built]
    sizes = count(completions)
    write_jsonl(
        options.out_dir / "train-raw.jsonl",
        (
            {"prompt": p, "completion": c}
            for (_, p, _), c in zip(built, completions, strict=True)
        ),
    )
    manifest: list[dict[str, object]] = []
    for index, ((row, _, prompt_size), size) in enumerate(
        zip(built, sizes, strict=True)
    ):
        report.kept[row.source, row.language] += 1
        report.tokens[row.source, row.language] += prompt_size + size
        manifest.append({
            "row": index, "source": row.source, "licence": LICENCES[row.source],
            "language": row.language, "db_id": row.db_id, "tokens": prompt_size + size,
        })  # fmt: skip
    write_jsonl(options.out_dir / "manifest.jsonl", manifest)
    return report
