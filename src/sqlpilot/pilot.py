"""Pilot run of base Qwen3.5-4B on MultiSpider dev, written for a Kaggle T4 notebook.

Prompt and extraction follow a public Qwen3.5 Spider benchmark, so scores compare.

Usage: python pilot.py [--per-language N] [--output DIR]
It appends to DIR/predictions.jsonl after every batch and resumes from that file.
"""

import argparse
import importlib
import json
import os
import random
import re
import sqlite3
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import sqlparse
from sqlparse.exceptions import SQLParseError

from sqlpilot.execacc import execution_match

if TYPE_CHECKING:
    from collections.abc import Callable

LANGUAGES = ("en", "de", "fr", "ja", "zh")
MODEL_ID = "Qwen/Qwen3.5-4B"
DATASET_URL = (
    "https://huggingface.co/datasets/dreamerdeo/multispider/resolve/main/dataset/"
)
SEED = 0
SYSTEM_PROMPT = """
You are an expert SQLite data analyst.

You will be given a database schema, an optional hint, and a question.
Write a single SQLite query that answers the question.

Rules:
- Use only the tables and columns present in the schema.
- Use the hint when it is provided; it explains domain terms in the question.
- Return exactly the columns the question asks for, nothing more.
- Output only the query, inside a single ```sql code block.
- Do not explain your reasoning and do not write any text outside the code block.
"""


class GenerationOutOfMemoryError(Exception):
    """Raised by a generator when a batch ran out of GPU memory."""


@dataclass(frozen=True)
class Question:
    id: int
    language: str
    db_path: Path
    question: str
    gold: str


def fetch(relative: str, root: Path) -> Path:
    target = root / relative
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".part")
        with urllib.request.urlopen(DATASET_URL + relative) as response:  # noqa: S310 - fixed https URL
            partial.write_bytes(response.read())
        partial.replace(target)
    return target


def load_questions(
    root: Path, languages: tuple[str, ...] = LANGUAGES
) -> list[Question]:
    loaded: list[Question] = []
    for language in languages:
        dev = fetch(f"multispider/with_english_value/dev_{language}.json", root)
        for index, item in enumerate(json.loads(dev.read_text(encoding="utf-8"))):
            db_id = item["db_id"]
            db_path = fetch(f"spider/database/{db_id}/{db_id}.sqlite", root)
            loaded.append(
                Question(index, language, db_path, item["question"], item["query"])
            )
    return loaded


def sample_ids(total: int, count: int, seed: int) -> list[int]:
    return sorted(random.Random(seed).sample(range(total), count))  # noqa: S311 - sampling, not security


def schema_of(db_path: Path) -> str:
    connection = sqlite3.connect(db_path)
    try:
        rows = connection.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND sql IS NOT NULL"
        ).fetchall()
    finally:
        connection.close()
    return "\n".join(f"{sql};" for (sql,) in rows)


def build_prompt(schema: str, question: str) -> str:
    return f"Database schema:\n{schema}\n\nHint: None\n\nQuestion: {question}"


def extract_sql(output: str) -> str:
    """Take the last fenced block, drop comments and cut at the first semicolon."""
    blocks = re.findall(r"```(?:sql)?\s*(.*?)```", output, re.DOTALL | re.IGNORECASE)
    if not blocks:
        return ""
    try:
        sql = str(sqlparse.format(blocks[-1], strip_comments=True))
    except SQLParseError:
        return ""
    return re.sub(r"\s+", " ", sql.split(";", maxsplit=1)[0]).strip()


class Generator:
    """Greedy FP16 batch generation with thinking off. Needs torch and a GPU."""

    def __init__(self, model_id: str = MODEL_ID, max_new_tokens: int = 2048) -> None:
        # Must be set before torch is first imported. Imported here so the local
        # gate never needs torch or transformers.
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        self._torch = importlib.import_module("torch")
        transformers = importlib.import_module("transformers")
        self._tokenizer = transformers.AutoTokenizer.from_pretrained(
            model_id, padding_side="left"
        )
        self._model = (
            transformers.AutoModelForImageTextToText.from_pretrained(
                model_id, dtype=self._torch.float16
            )
            .to("cuda")
            .eval()
        )
        self._max_new_tokens = max_new_tokens

    def __call__(self, prompts: list[str]) -> list[str]:
        texts = [
            self._tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for prompt in prompts
        ]
        batch = self._tokenizer(texts, return_tensors="pt", padding=True).to("cuda")
        try:
            with self._torch.inference_mode():
                generated = self._model.generate(
                    **batch, max_new_tokens=self._max_new_tokens, do_sample=False
                )
        except self._torch.OutOfMemoryError as error:
            del batch
            self._torch.cuda.empty_cache()
            raise GenerationOutOfMemoryError from error
        new_tokens = generated[:, batch["input_ids"].shape[1] :]
        return self._tokenizer.batch_decode(new_tokens, skip_special_tokens=True)


def generate_split(
    generate: Callable[[list[str]], list[str]], prompts: list[str]
) -> list[str | None]:
    """Halve the batch on out-of-memory. None marks a lone prompt that still fails."""
    try:
        return list(generate(prompts))
    except GenerationOutOfMemoryError:
        if len(prompts) == 1:
            return [None]
    middle = len(prompts) // 2
    return generate_split(generate, prompts[:middle]) + generate_split(
        generate, prompts[middle:]
    )


def run(
    questions: list[Question],
    generate: Callable[[list[str]], list[str]],
    output: Path,
    batch_size: int,
) -> None:
    """Generate and score in batches, appending each batch to the output file."""
    done: set[tuple[str, int]] = set()
    if output.exists():
        for line in output.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            done.add((row["language"], row["id"]))
    pending = [q for q in questions if (q.language, q.id) not in done]
    for start in range(0, len(pending), batch_size):
        batch = pending[start : start + batch_size]
        prompts = [build_prompt(schema_of(q.db_path), q.question) for q in batch]
        began = time.perf_counter()
        outputs = generate_split(generate, prompts)
        per_question = (time.perf_counter() - began) / len(batch)
        lines: list[str] = []
        for q, text in zip(batch, outputs, strict=True):
            prediction = "" if text is None else extract_sql(text)
            row = {
                "id": q.id,
                "language": q.language,
                "prediction": prediction,
                "gold": q.gold,
                "correct": text is not None
                and execution_match(q.db_path, prediction, q.gold),
                "seconds": per_question,
            }
            if text is None:
                row["error"] = "oom"
            lines.append(json.dumps(row, ensure_ascii=False) + "\n")
        with output.open("a", encoding="utf-8") as file:
            file.writelines(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-language", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output", type=Path, default=Path("/kaggle/working"))
    parser.add_argument(
        "--data", type=Path, default=Path(tempfile.gettempdir()) / "multispider"
    )
    args = parser.parse_args(argv)
    questions = load_questions(args.data)
    chosen = set(sample_ids(len(questions) // len(LANGUAGES), args.per_language, SEED))
    args.output.mkdir(parents=True, exist_ok=True)
    run(
        [q for q in questions if q.id in chosen],
        Generator(),
        args.output / "predictions.jsonl",
        args.batch_size,
    )


if __name__ == "__main__":
    main()
