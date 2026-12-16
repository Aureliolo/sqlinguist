"""Write the Hugging Face dataset folder of the second release, with its v2 config.

Usage: sqlpilot-data release-v2 --live DIR --training training.json --out DIR
DIR given as --live is the first release's folder (data/train.jsonl, data/dev_*.jsonl).
Its files are copied, and data/v2.jsonl holds the rows the model was trained on. The
training JSON needs train_file (the manifest, next to train-raw.jsonl) and may carry
adaptive_data and source_datasets as card.py describes.
"""

import json
import re
import shutil
from collections import Counter
from typing import TYPE_CHECKING, Any

from sqlpilot.adaption import (
    BIRD,
    SPIDER,
    Stage,
    load_stages,
    totals,
    translation_table,
)
from sqlpilot.release import (
    DEV_NAMES,
    NAMES,
    SOURCE_IDS,
    TRAIN_FILE,
    counts,
    sections,
    size_category,
)
from sqlpilot.spiderdata import read_jsonl, write_jsonl
from sqlpilot.summary import join_names

if TYPE_CHECKING:
    from pathlib import Path

V2_FILE = "data/v2.jsonl"
SOURCE_NAMES = {
    "spider": "Spider train",
    "bird": "BIRD train (filtered)",
    "synsql": "SynSQL-2.5M",
}
HF_DATASET = "Aureliolo/sqlinguist-spider-multilingual"
MODEL_URL = "https://huggingface.co/Aureliolo/SQLinguist-4B"
SQL_BLOCK = re.compile(r"```sql\n(.*?)\n```", re.DOTALL)
LICENCE_IDS = {"CC BY-SA 4.0": "cc-by-sa-4.0", "Apache-2.0": "apache-2.0"}


def v2_rows(training: dict[str, Any], folder: Path) -> list[dict[str, object]]:
    """Join each manifest row with its prompt and completion by position."""
    manifest = read_jsonl(folder / training["train_file"])
    raw = read_jsonl((folder / training["train_file"]).with_name("train-raw.jsonl"))
    if len(manifest) != len(raw):
        msg = f"manifest has {len(manifest)} rows but train-raw has {len(raw)}"
        raise ValueError(msg)
    if any(row["db_id"] == "formula_1" for row in manifest):
        msg = "the training rows still hold formula_1"
        raise ValueError(msg)
    return [
        {
            "source": m["source"],
            "language": m["language"],
            "db_id": m["db_id"],
            "licence": m["licence"],
            "prompt": r["prompt"],
            "completion": r["completion"],
        }
        for m, r in zip(manifest, raw, strict=True)
    ]


def _source_table(rows: list[dict[str, object]]) -> list[str]:
    lines = [
        "| Source | Licence | Rows | Databases |",
        "| --- | --- | ---: | ---: |",
    ]
    for source, count in Counter(str(r["source"]) for r in rows).most_common():
        found = [r for r in rows if r["source"] == source]
        licences = sorted({str(r["licence"]) for r in found})
        databases = len({r["db_id"] for r in found})
        name = SOURCE_NAMES.get(source, source)
        lines.append(f"| {name} | {', '.join(licences)} | {count:,} | {databases:,} |")
    return lines


def _language_table(rows: list[dict[str, object]]) -> list[str]:
    counts = Counter(str(r["language"]) for r in rows)
    names = sorted(counts, key=lambda x: (x != "en", x))
    half = (len(names) + 1) // 2
    left, right = names[:half], names[half:]
    lines = [
        "| Language | Rows | | Language | Rows |",
        "| --- | ---: | --- | --- | ---: |",
    ]
    for i, x in enumerate(left):
        other = right[i] if i < len(right) else None
        second = f"{NAMES[other]} | {counts[other]:,}" if other is not None else " | "
        lines.append(f"| {NAMES[x]} | {counts[x]:,} | | {second} |")
    return lines


def _example(rows: list[dict[str, object]]) -> list[str]:
    found = next(
        (r for r in rows if r["source"] == "spider" and r["language"] == "de"), None
    )
    if found is None:
        return []
    question = str(found["prompt"]).rsplit("Question: ", 1)[1].strip()
    sql = SQL_BLOCK.search(str(found["completion"]))
    query = sql[1].strip() if sql else str(found["completion"])
    return [
        "## One row of `v2`",
        "",
        "| Field | Example |",
        "| --- | --- |",
        f"| `source` | `{found['source']}` |",
        f"| `language` | `{found['language']}` |",
        f"| `db_id` | `{found['db_id']}` |",
        f"| `licence` | `{found['licence']}` |",
        (
            "| `prompt` | System text, then the schema with example values,"
            f" `Hint: None`, and the question: *{question}* |"
        ),
        f"| `completion` | `{query}`, inside a sql code block |",
        "",
        "The prompt is the full user turn the model saw.",
        "",
    ]


def _configs(
    rows: list[dict[str, object]], stages: list[Stage], out: Path, dev: list[str]
) -> list[str]:
    spider = next((s.sent for s in stages if s.source == SPIDER), 0)
    lines = [
        "| Config | Split | Rows | What it holds |",
        "| --- | --- | ---: | --- |",
        (
            f"| `v2` | train | {len(rows):,} | The rows SQLinguist-4B was trained on,"
            " as prompt and completion |"
        ),
    ]
    for x in dev:
        total = sum(counts(out / f"data/dev_{x}.jsonl")[0].values())
        what = f"Spider dev questions, machine-translated into {DEV_NAMES[x]}"
        lines.append(f"| `dev_{x}` | test | {total:,} | {what} |")
    first = sum(counts(out / TRAIN_FILE)[0].values())
    what = f"Spider part of the first release: {spider:,} English questions and their"
    lines.append(f"| `default` | train | {first:,} | {what} translations |")
    return lines


def _steps(stages: list[Stage], rows: list[dict[str, object]]) -> list[str]:
    by_source = {s.source: s for s in stages}
    spider = by_source.get(SPIDER)
    bird = by_source.get(BIRD)
    total = totals(stages)
    synsql = sum(r["source"] == "synsql" for r in rows)
    pick = (
        f"A stratified sample of {spider.sent:,} Spider train questions."
        if spider
        else ""
    )
    if bird:
        cap = f", at most {bird.per_database} per database" if bird.per_database else ""
        pick += (
            f" The {bird.sent:,} hardest runnable BIRD train questions{cap}, with"
            " BIRD dev databases skipped."
        )
    return [
        f"1. **Pick questions.** {pick.strip()}",
        (
            "2. **Protect values.** A value from the gold SQL that the question holds"
            " once, as a whole word, became a placeholder. It went back in after"
            " translation, so names and numbers survive."
        ),
        (
            "3. **Translate.** Adaption's Adaptive Data, in raw processing mode,"
            f" translated all {total.sent:,} questions into {total.languages}"
            " languages. BIRD hints stay in English."
        ),
        (
            "4. **Check.** A script dropped a translation that lost or invented a"
            " placeholder, came back unchanged or empty, was mostly in the wrong"
            " script (Japanese, Chinese, Hindi), or lost a SQL value or a code-like"
            " name from the English question."
        ),
        (
            "5. **Assemble.** Translated rows joined the English Spider and BIRD"
            f" train rows and {synsql:,} SynSQL-2.5M rows. Each row is written in the"
            " prompt format the model uses."
        ),
        "",
        (
            f"Of {total.asked:,} requested translations, {total.returned:,} came back"
            f" and {total.kept:,} passed the checks."
        ),
        "",
        "<details>",
        "<summary>Translations returned and kept, per language</summary>",
        "",
        *translation_table(stages),
        "",
        "</details>",
        "",
    ]


def _test_sets(out: Path, dev: list[str]) -> list[str]:
    if not dev:
        return []
    names = [NAMES[x] for x in dev]
    fallback = [
        f"{sum(counts(out / f'data/dev_{x}.jsonl')[1].values())} in {NAMES[x]}"
        for x in dev
    ]
    return [
        f"## Test sets {join_names([f'`dev_{x}`' for x in dev])}",
        "",
        (
            f"No public Spider dev set exists in {' or '.join(names)}, so we made"
            " these with the same pipeline. They run on the stock Spider dev"
            " databases. People have not checked them. A few questions are still in"
            f" English: {join_names(fallback)}, marked `english_fallback`."
        ),
        "",
    ]


def _body(
    rows: list[dict[str, object]],
    stages: list[Stage],
    out: Path,
    dev: list[str],
) -> list[str]:
    databases = len({r["db_id"] for r in rows})
    languages = len({r["language"] for r in rows})
    tests = join_names([f"{NAMES[x]}" for x in dev])
    intro = (
        f"{len(rows):,} text-to-SQL training rows from {databases:,} databases,"
        f" with questions in {languages} languages. This is the exact data"
        f" [SQLinguist-4B]({MODEL_URL}) was trained on."
    )
    if dev:
        intro += f" It also holds Spider dev in {tests} as test sets."
    return [
        "# SQLinguist training data",
        "",
        intro,
        "",
        "```python",
        "from datasets import load_dataset",
        "",
        f'rows = load_dataset("{HF_DATASET}", "v2", split="train")',
        "```",
        "",
        "## Configs",
        "",
        *_configs(rows, stages, out, dev),
        "",
        *_example(rows),
        "## What is in it",
        "",
        *_source_table(rows),
        "",
        *_language_table(rows),
        "",
        (
            "English rows are the original questions plus all SynSQL-2.5M rows. Every"
            " other language is a translation of Spider and BIRD train questions. The"
            " SQL is never changed."
        ),
        "",
        "## How it was made",
        "",
        *_steps(stages, rows),
        *_test_sets(out, dev),
        "## Limitations",
        "",
        "- Translations were checked by script, not by people. Some will read oddly.",
        (
            "- No Spider dev or BIRD dev database is in the training rows. BIRD dev's"
            " formula_1 database is removed too, although Spider train holds it."
        ),
        (
            "- The SQLite databases are not included. Get them from the Spider, BIRD"
            " and SynSQL-2.5M releases."
        ),
        "",
        "## Licence",
        "",
        (
            "Each row carries its own licence. Spider and BIRD rows are CC BY-SA 4.0"
            " and SynSQL-2.5M rows are Apache-2.0. The dataset as a whole is CC BY-SA"
            " 4.0, since Spider's and BIRD's share-alike terms apply."
        ),
        "",
        (
            "Built from Spider ([Yu et al., 2018](https://aclanthology.org/D18-1425/)),"
            " BIRD ([Li et al., 2023](https://arxiv.org/abs/2305.03111)) and"
            " SynSQL-2.5M ([Li et al., 2025](https://arxiv.org/abs/2503.02240))."
        ),
        "",
    ]


def write_v2(live: Path, training_json: Path, out: Path) -> None:
    """Write out/data (copied and v2), and the rewritten README.md."""
    training: dict[str, Any] = json.loads(training_json.read_text(encoding="utf-8"))
    rows = v2_rows(training, training_json.parent)
    stages = load_stages(training, training_json.parent)
    dev_languages = sorted(
        p.stem.removeprefix("dev_") for p in (live / "data").glob("dev_*.jsonl")
    )
    if unknown := [x for x in dev_languages if x not in DEV_NAMES]:
        msg = f"unknown dev language: {', '.join(unknown)}"
        raise ValueError(msg)
    shutil.rmtree(out / "data", ignore_errors=True)
    _ = shutil.copytree(live / "data", out / "data")
    _ = write_jsonl(out / V2_FILE, rows)
    configs, _, languages, _ = sections(out, dev_languages)
    languages = sorted(
        {*languages, *(str(r["language"]) for r in rows)},
        key=lambda x: (x != "en", x),
    )
    sources = [*SOURCE_IDS, *training.get("source_datasets", [])]
    licences = {str(r["licence"]) for r in rows}
    front = [
        "---",
        "license: cc-by-sa-4.0",
        "pretty_name: SQLinguist training data",
        "tags:",
        "- text-to-sql",
        "- sql",
        "source_datasets:",
        *(f"- {x}" for x in dict.fromkeys(sources)),
        "language:",
        *(f"- {x}" for x in languages),
        "task_categories:",
        "- text-generation",
        "- table-question-answering",
        "size_categories:",
        f"- {size_category(len(rows))}",
        "configs:",
        *configs,
        "- config_name: v2",
        "  data_files:",
        "  - split: train",
        f"    path: {V2_FILE}",
        "---",
        "",
    ]
    if not licences <= set(LICENCE_IDS):
        msg = f"a row licence has no known id: {sorted(licences - set(LICENCE_IDS))}"
        raise ValueError(msg)
    text = "\n".join([
        *front,
        *_body(rows, stages, out, sorted(dev_languages, key=list(NAMES).index)),
    ])
    _ = (out / "README.md").write_text(text, encoding="utf-8", newline="\n")
