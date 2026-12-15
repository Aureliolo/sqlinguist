"""Spider train rows: load, execution filter, database overlap check, stratified pick.

Usage: load_train(spider_dir), execution_filter(rows, spider_dir), check_overlap(rows,
test_sets), select(rows, n, seed). Rows travel between steps as JSONL files.
"""

import json
import random
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

from sqlpilot.execacc import run_query
from sqlpilot.hardness import hardness

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from pathlib import Path

QUERY_TIMEOUT_SECONDS = 5.0


@dataclass(frozen=True)
class Example:
    id: int
    db_id: str
    question: str
    query: str
    hardness: str


def db_path(spider: Path, db_id: str) -> Path:
    return spider / "database" / db_id / f"{db_id}.sqlite"


def write_jsonl(path: Path, rows: Iterable[object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as file:
        file.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_examples(path: Path, examples: Iterable[Example]) -> None:
    write_jsonl(path, (asdict(example) for example in examples))


def read_examples(path: Path) -> list[Example]:
    return [
        Example(
            int(row["id"]), row["db_id"], row["question"], row["query"], row["hardness"]
        )
        for row in read_jsonl(path)
    ]


def load_train(spider: Path) -> list[Example]:
    """Read train_spider.json only, since train_others.json comes from other sources."""
    items = json.loads((spider / "train_spider.json").read_text(encoding="utf-8"))
    return [
        Example(
            index, item["db_id"], item["question"], item["query"], hardness(item["sql"])
        )
        for index, item in enumerate(items)
    ]


def db_ids_of(path: Path) -> set[str]:
    """Read the db_id of every item in a test set file (a JSON list of items)."""
    return {item["db_id"] for item in json.loads(path.read_text(encoding="utf-8"))}


def check_overlap(rows: Iterable[Example], test_sets: dict[str, set[str]]) -> None:
    """Raise ValueError naming the shared db_ids of every test set that shares any."""
    train = {row.db_id for row in rows}
    shared = {
        name: sorted(train & ids) for name, ids in test_sets.items() if train & ids
    }
    if shared:
        msg = f"train and test sets share databases: {shared}"
        raise ValueError(msg)


def gold_fault(
    db: Path, sql: str, timeout: float = QUERY_TIMEOUT_SECONDS
) -> str | None:
    """Say why a gold query is unusable (error, timeout, no_rows, null_only)."""
    began = time.monotonic()
    result = run_query(db, sql, timeout)
    if result is None:
        return "timeout" if time.monotonic() - began >= timeout else "error"
    if not result:
        return "no_rows"
    if all(value is None for result_row in result for value in result_row):
        return "null_only"
    return None


def execution_filter(
    rows: Iterable[Example],
    spider: Path,
    timeout: float = QUERY_TIMEOUT_SECONDS,
    locate: Callable[[Path, str], Path] = db_path,
) -> tuple[list[Example], Counter[str]]:
    """Keep rows whose gold query runs, ends in time and returns a non-NULL value."""
    kept: list[Example] = []
    dropped: Counter[str] = Counter()
    for row in rows:
        fault = gold_fault(locate(spider, row.db_id), row.query, timeout)
        if fault is None:
            kept.append(row)
        else:
            dropped[fault] += 1
    return kept, dropped


def select(rows: list[Example], count: int, seed: int) -> list[Example]:
    """Pick count rows, spread over (database, hardness) strata by size."""
    if count >= len(rows):
        return sorted(rows, key=lambda row: row.id)
    strata: defaultdict[tuple[str, str], list[Example]] = defaultdict(list)
    for row in sorted(rows, key=lambda row: row.id):
        strata[row.db_id, row.hardness].append(row)
    keys = sorted(strata)
    quotas = {key: count * len(strata[key]) // len(rows) for key in keys}
    # Largest remainders take the spare places, so the total is exactly count.
    by_remainder = sorted(keys, key=lambda key: -(count * len(strata[key]) % len(rows)))
    for key in by_remainder[: count - sum(quotas.values())]:
        quotas[key] += 1
    rng = random.Random(seed)  # ruff: ignore[suspicious-non-cryptographic-random-usage] - a reproducible sample, not security
    picked = [row for key in keys for row in rng.sample(strata[key], quotas[key])]
    return sorted(picked, key=lambda row: row.id)
