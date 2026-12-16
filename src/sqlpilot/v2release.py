"""Write the Hugging Face dataset folder of the second release, with its v2 config.

Usage: sqlpilot-data release-v2 --live DIR --training training.json --out DIR
DIR given as --live is the first release's folder (data/train.jsonl, data/dev_*.jsonl).
Its files are copied, and data/v2.jsonl holds the rows the model was trained on. The
training JSON needs train_file (the manifest, next to train-raw.jsonl) and may carry
adaptive_data and source_datasets as card.py describes.
"""

import json
import shutil
from collections import Counter
from typing import TYPE_CHECKING, Any

from sqlpilot.adaption import Stage, load_stages, section
from sqlpilot.release import (
    CITATION,
    DEV_NAMES,
    NAMES,
    SOURCE_IDS,
    sections,
    size_category,
)
from sqlpilot.spiderdata import read_jsonl, write_jsonl

if TYPE_CHECKING:
    from pathlib import Path

V2_FILE = "data/v2.jsonl"
SOURCE_NAMES = {"spider": "Spider", "bird": "BIRD", "synsql": "SynSQL-2.5M"}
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
    lines = ["| Source | Licence | Rows | Databases |", "| --- | --- | --- | --- |"]
    for source, count in Counter(str(r["source"]) for r in rows).most_common():
        found = [r for r in rows if r["source"] == source]
        licences = sorted({str(r["licence"]) for r in found})
        databases = len({r["db_id"] for r in found})
        name = SOURCE_NAMES.get(source, source)
        lines.append(f"| {name} | {', '.join(licences)} | {count:,} | {databases} |")
    return lines


def _language_table(rows: list[dict[str, object]]) -> list[str]:
    counts = Counter(str(r["language"]) for r in rows)
    lines = ["| Language | Rows |", "| --- | --- |"]
    lines += [
        f"| {NAMES.get(x, x)} ({x}) | {counts[x]:,} |"
        for x in sorted(counts, key=lambda x: (x != "en", x))
    ]
    return lines


def _bird_pick(stages: list[Stage]) -> list[str]:
    found = [s for s in stages if s.source == SOURCE_NAMES["bird"]]
    if not found:
        return []
    stage = found[0]
    cap = f", at most {stage.per_database} per database" if stage.per_database else ""
    return [
        "### How the BIRD questions were picked",
        "",
        (
            f"The {stage.sent:,} hardest runnable questions of the BIRD train set were"
            " chosen. Hardness is Spider's classifier applied to the BIRD SQL text,"
            " with the longest SQL first within a level"
            f"{cap}. Databases that also appear in BIRD dev were skipped, and the"
            " sample is seeded. The questions were translated and the English"
            " hints were kept."
        ),
        "",
    ]


def _body(
    rows: list[dict[str, object]],
    stages: list[Stage],
    training: dict[str, Any],
    first: list[str],
) -> list[str]:
    databases = len({r["db_id"] for r in rows})
    return [
        "# SQLinguist training data: multilingual text-to-SQL",
        "",
        (
            "This dataset holds the data behind SQLinguist-4B, a Qwen3.5-4B LoRA"
            " tuned for text-to-SQL in several languages. It has two parts: the"
            " rows the current model was trained on (config `v2`), and the Spider"
            " part of the first release (config `default`) with two extra test sets."
        ),
        "",
        "## Config v2",
        "",
        (
            f"{len(rows):,} rows from {databases} databases, each with the prompt and"
            " completion the model saw. Columns: source, language, db_id, licence,"
            " prompt, completion. The prompt holds the system text, the schema, the"
            " hint and the question. The completion is a fenced SQL block."
        ),
        "",
        *_source_table(rows),
        "",
        *_language_table(rows),
        "",
        *_bird_pick(stages),
        "### What was left out",
        "",
        (
            "formula_1 is a BIRD dev database. It is not in these rows, even where"
            " Spider train holds it."
        ),
        "",
        *section(stages, training, tuning=False),
        "## Config default and the dev sets",
        "",
        "This part is the first release. It holds Spider train questions only.",
        "",
        *first,
        "## Databases",
        "",
        (
            "The SQLite databases are not included. Get them from the Spider and BIRD"
            " releases."
        ),
        "",
        "## Licence and citation",
        "",
        (
            "Each row carries its licence. Spider and BIRD rows are CC BY-SA 4.0,"
            " SynSQL-2.5M rows are Apache-2.0. The dataset as a whole is released"
            " under CC BY-SA 4.0, since the share-alike terms of Spider and BIRD"
            " apply to the rows that come from them."
        ),
        "",
        "```",
        CITATION,
        "```",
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
    configs, first, languages, _ = sections(out, dev_languages)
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
        "- multilingual",
        "multilinguality:",
        "- multilingual",
        "source_datasets:",
        *(f"- {x}" for x in dict.fromkeys(sources)),
        "language:",
        *(f"- {x}" for x in languages),
        "task_categories:",
        "- table-question-answering",
        "- text-generation",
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
    text = "\n".join([*front, *_body(rows, stages, training, first)])
    _ = (out / "README.md").write_text(text, encoding="utf-8", newline="\n")
