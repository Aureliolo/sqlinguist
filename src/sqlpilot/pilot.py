"""Pilot run of base Qwen3.5-4B on MultiSpider dev, written for a Kaggle T4 notebook.

Matches a public Qwen3.5 Spider benchmark in the system prompt, the user template
and the schema text (identical for all 20 Spider dev databases). MultiSpider dev_en is
identical to the benchmark's 1,034 validation questions, with the same gold SQL and
db_id. It differs in the extraction, which keeps the first statement, and in batched
FP16 decoding.

Usage: python pilot.py [--batch-size N] [--dtype float16|bfloat16] [--output DIR]
       [--model DIR | --hub-model ID] [--languages en,de] [--extra LANG=FILE]
       [--bird DIR] [--resume FILE] [--prompt-version v1|v2]
       [--single-turn] [--limit N] [--keep-raw] [--bare-sql]
       [--vote N [--temperature T] [--top-p P]]
--bird DIR scores BIRD dev from DIR: label bird, evidence as the hint, BIRD's
row-set rule.
--keep-raw adds the raw decoded output to every row as "raw".
--bare-sql takes an answer with no fenced block as the SQL itself.
--vote N (BIRD only) samples N candidates per question, keeps one from the largest
group with the same result rows and writes all N to DIR/candidates-NAME.jsonl.
--limit scores the same N seeded-random question indices in every language and run.
It scores one model: the base model, a PEFT LoRA adapter directory or a full model
directory, or a Hub causal LM by id (--hub-model). It appends to
DIR/predictions-NAME.jsonl after every batch and resumes from that file, or from
--resume, which must carry the same name.
"""

import argparse
import importlib
import json
import random
import re
import shutil
import sqlite3
import sys
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import sqlparse
from sqlparse.exceptions import SQLParseError

from sqlpilot.execacc import bird_match, choose, execution_match, open_readonly

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping

QUOTES = {"'": "'", '"': '"', "`": "`", "[": "]"}
FENCE_TAGS = "sql|sqlite|sqlite3|mysql|postgresql|postgres|pgsql|plsql|tsql"
LANGUAGES = ("en", "de", "fr", "ja", "zh", "es", "vi", "pt")
MODEL_ID = "Qwen/Qwen3.5-4B"
SAMPLE_SEED = 0
SAMPLING_SEED = 1234
BIRD = "bird"
DOWNLOAD_TIMEOUT_SECONDS = 60
DATASET_URL = (
    "https://huggingface.co/datasets/dreamerdeo/multispider/resolve/main/dataset/"
)
PORTUGUESE_URL = (
    "https://huggingface.co/datasets/Marchanjo/spider-pt/resolve/main/dev.json"
)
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


SYSTEM_PROMPT_V2 = (
    SYSTEM_PROMPT
    + """- Use SQLite syntax only: no YEAR() or other MySQL function, use strftime.
- Cast to REAL before dividing, so ratios and percentages are not rounded down.
- Quote a table or column name with a space or odd character in "" or backticks.
- When the hint gives a literal value or a formula, use it as given.
"""
)
SYSTEM_PROMPTS = {"v1": SYSTEM_PROMPT, "v2": SYSTEM_PROMPT_V2}
DEFAULT_PROMPT_VERSION = "v2"
TABLE_SQL = "SELECT name, sql FROM sqlite_master WHERE type = 'table' AND sql NOT NULL"
VALUES_PER_COLUMN = 3
VALUE_CHARS = 60

# Allocation failures torch raises as a plain RuntimeError instead of OutOfMemoryError.
_ALLOCATION_FAILURES = (
    "CUBLAS_STATUS_ALLOC_FAILED",
    "unable to find an engine to execute this computation",
    "bad allocation",
)


class GenerationOutOfMemoryError(Exception):
    """Raised by a generator when a batch ran out of GPU memory."""


@dataclass(frozen=True)
class Question:
    id: int
    language: str
    db_path: Path
    question: str
    gold: str
    evidence: str = ""


def fetch(relative: str, root: Path, url: str | None = None) -> Path:
    target = root / relative
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".part")
        with urllib.request.urlopen(  # ruff: ignore[suspicious-url-open-usage] - fixed https URL
            url or DATASET_URL + relative, timeout=DOWNLOAD_TIMEOUT_SECONDS
        ) as response:
            _ = partial.write_bytes(response.read())
        _ = partial.replace(target)
    return target


def dev_file(language: str, root: Path, local: Mapping[str, Path]) -> Path:
    if language in local:
        return local[language]
    if language == "pt":
        return fetch("spider-pt/dev.json", root, PORTUGUESE_URL)
    return fetch(f"multispider/with_english_value/dev_{language}.json", root)


def read_dev(path: Path) -> list[dict[str, Any]]:
    """Read a dev file: a Spider dev JSON list, or the released JSON Lines."""
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return json.loads(text)


def load_questions(
    root: Path,
    languages: tuple[str, ...] = LANGUAGES,
    local: Mapping[str, Path] | None = None,
) -> list[Question]:
    """Read every question of every language, which must line up by index.

    A language in local is read from that Spider dev-shaped file instead of the web.

    The paired comparison across languages needs the same database and gold query at
    each index, so a file that differs raises ValueError.
    """
    files = {
        language: read_dev(dev_file(language, root, local or {}))
        for language in languages
    }
    first = files[languages[0]]
    for language, items in files.items():
        if [(i["db_id"], i["query"]) for i in items] != [
            (i["db_id"], i["query"]) for i in first
        ]:
            msg = f"dev_{language} does not line up with dev_{languages[0]}"
            raise ValueError(msg)
    return [
        Question(
            index,
            language,
            fetch(f"spider/database/{item['db_id']}/{item['db_id']}.sqlite", root),
            item["question"],
            item["query"],
        )
        for language, items in files.items()
        for index, item in enumerate(items)
    ]


def load_bird(root: Path) -> list[Question]:
    """Read BIRD dev from a folder holding dev.json, labelled bird.

    A database is found as DB/DB.sqlite anywhere under root, since a Kaggle dataset
    unpacks its zip at an unknown depth.
    """
    databases = {
        path.parent.name: path
        for path in root.rglob("*.sqlite")
        if path.stem == path.parent.name
    }
    return [
        Question(
            index,
            BIRD,
            databases[item["db_id"]],
            item["question"],
            item["SQL"],
            item["evidence"],
        )
        for index, item in enumerate(read_dev(root / "dev.json"))
    ]


def limit_questions(questions: list[Question], limit: int) -> list[Question]:
    """Keep a seeded sample of limit indices, the same in every language.

    The languages line up by index, so one index set keeps base and tuned runs paired.
    """
    indices = sorted({q.id for q in questions})
    if limit >= len(indices):
        return questions
    rng = random.Random(SAMPLE_SEED)  # ruff: ignore[suspicious-non-cryptographic-random-usage] - a reproducible sample, not security
    chosen = set(rng.sample(indices, limit))
    return [q for q in questions if q.id in chosen]


def quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _example_values(connection: sqlite3.Connection, table: str) -> list[str]:
    """Comment lines with the first distinct non-null values of each column.

    The values depend on the database only, never on a question. LIMIT inside the
    query lets SQLite stop at the third distinct value instead of scanning the table.
    """
    lines: list[str] = []
    columns = cast(
        "list[tuple[int, str]]",
        [row[:2] for row in connection.execute(f"PRAGMA table_info({quote(table)})")],
    )
    quoted = quote(table)
    for _, column in columns:
        name = quote(column)
        query = f"SELECT DISTINCT {name} FROM {quoted} "  # ruff: ignore[suspicious-sql-string-construction] - quoted identifiers cannot be bound
        query += f"WHERE {name} IS NOT NULL LIMIT {VALUES_PER_COLUMN}"
        try:
            found = connection.execute(query).fetchall()
        except sqlite3.Error:
            continue
        shown = [
            "<blob>"
            if isinstance(value, bytes)
            else f"'{' '.join(str(value)[:VALUE_CHARS].split())}'"
            if isinstance(value, str)
            else str(value)
            for (value,) in found
        ]
        if shown:
            lines.append(f"-- {column}: {', '.join(shown)}")
    return lines


def schema_of(
    db_path: Path,
    version: str = "v1",
    tables: Collection[str] | None = None,
) -> str:
    """CREATE TABLE text, from v2 on with example values after each table.

    tables keeps only those tables, for a training prompt that trims a huge schema.
    Dev, scoring and demo prompts pass none and keep every table.
    """
    connection = open_readonly(db_path)
    connection.text_factory = partial(bytes.decode, errors="ignore")
    try:
        rows = cast(
            "list[tuple[str, str]]",
            connection.execute(TABLE_SQL).fetchall(),
        )
        parts = [
            "\n".join([
                sql.replace("\r\n", "\n"),
                *(_example_values(connection, name) if version != "v1" else []),
            ])
            for name, sql in rows
            if tables is None or name in tables
        ]
    finally:
        connection.close()
    return "\n\n".join(parts)


def build_prompt(schema: str, question: str, hint: str = "") -> str:
    return (
        f"Database schema:\n{schema}\n\nHint: {hint or 'None'}\n\nQuestion: {question}"
    )


def _first_statement(sql: str) -> str:
    closer = ""
    for index, char in enumerate(sql):
        if closer:
            if char == closer:
                closer = ""
        elif char in QUOTES:
            closer = QUOTES[char]
        elif char == ";":
            return sql[:index]
    return sql


def extract_sql(output: str, *, bare: bool = False) -> str:
    """Take the last fenced block, drop comments and cut at the first statement end.

    With bare, an output with no fenced block is taken whole as the SQL, minus a
    stray opening or closing fence.
    """
    blocks = re.findall(
        rf"```(?:(?:{FENCE_TAGS})[ \t]*\r?\n|sql\b)?\s*(.*?)```",
        output,
        re.DOTALL | re.IGNORECASE,
    )
    if not blocks and not bare:
        return ""
    text = (
        blocks[-1] if blocks else re.sub(r"^\s*```\w*[ \t]*\r?\n?|```\s*$", "", output)
    )
    try:
        sql = str(sqlparse.format(text, strip_comments=True))
    except SQLParseError:
        return ""
    return re.sub(r"\s+", " ", _first_statement(sql)).strip()


class Generator:
    """Greedy FP16 batch generation with thinking off. Needs torch and a GPU.

    A model_dir holding adapter_config.json is a LoRA adapter on MODEL_ID, merged for
    speed. Any other model_dir is a full model. A hub_model is a Hub causal LM loaded as
    it is and spread over the GPUs.
    """

    def __init__(  # ruff: ignore[too-many-parameters] - one keyword per scorer option
        self,
        model_dir: Path | None = None,
        max_new_tokens: int = 2048,
        *,
        single_turn: bool = False,
        hub_model: str | None = None,
        dtype: str = "float16",
        prompt_version: str = DEFAULT_PROMPT_VERSION,
    ) -> None:
        super().__init__()
        self._single_turn = single_turn
        self._seeded = False
        self._version = prompt_version
        adapter = (
            model_dir
            if model_dir and (model_dir / "adapter_config.json").exists()
            else None
        )
        model_id = hub_model or (
            str(model_dir) if model_dir and not adapter else MODEL_ID
        )
        # Imported here so the local gate never needs torch or transformers.
        self._torch = importlib.import_module("torch")
        precision = getattr(self._torch, dtype)
        transformers = importlib.import_module("transformers")
        self._tokenizer = transformers.AutoTokenizer.from_pretrained(
            model_id, padding_side="left"
        )
        if hub_model is not None:
            # Spreads a 7B model over both T4s.
            model = transformers.AutoModelForCausalLM.from_pretrained(
                model_id, dtype=precision, device_map="auto"
            )
        else:
            model = transformers.AutoModelForImageTextToText.from_pretrained(
                model_id, dtype=precision
            )
        if adapter:
            peft = importlib.import_module("peft")
            wrapped = peft.PeftModel.from_pretrained(model, str(adapter))
            self._check_adapter(adapter, wrapped)
            model = wrapped.merge_and_unload()
        self._model = (model if hub_model is not None else model.to("cuda")).eval()
        self._max_new_tokens = max_new_tokens

    @staticmethod
    def _check_adapter(model_dir: Path, wrapped: Any) -> None:  # ruff: ignore[any-type] - peft model is untyped
        """Refuse an adapter for another base or whose weights did not all load.

        PEFT only warns on unmatched keys and leaves them at zero, so a merge would
        silently score the base model.
        """
        config = json.loads((model_dir / "adapter_config.json").read_text("utf-8"))
        base = config.get("base_model_name_or_path")
        if (
            base is not None
            and re.split(r"[\\/]+", base.rstrip("\\/"))[-1].lower()
            != MODEL_ID.rsplit("/", maxsplit=1)[-1].lower()
        ):
            msg = f"adapter was trained on {base}, not {MODEL_ID}"
            raise ValueError(msg)
        weights = model_dir / "adapter_model.safetensors"
        if not weights.exists():
            return
        safetensors = importlib.import_module("safetensors")
        with safetensors.safe_open(str(weights), framework="pt") as stored:
            saved = list(stored.keys())
        loaded = set(wrapped.state_dict())
        missing = [
            key
            for key in saved
            if re.search(r"\.lora_[AB]\.weight$", key)
            and re.sub(r"\.(lora_[AB])\.weight$", r".\1.default.weight", key)
            not in loaded
        ]
        if missing:
            msg = f"{len(missing)} adapter weights match no base weight: {missing[0]}"
            raise ValueError(msg)

    def __call__(self, prompts: list[str]) -> list[str]:
        return self._generate(prompts, do_sample=False, repetition_penalty=1.0)

    def sample(
        self, prompts: list[str], *, samples: int, temperature: float, top_p: float
    ) -> list[list[str]]:
        """Decode samples candidates per prompt, from a seed fixed once per process."""
        if not self._seeded:
            self._torch.manual_seed(SAMPLING_SEED)
            self._seeded = True
        options: dict[str, Any] = {
            "do_sample": temperature > 0,
            "repetition_penalty": 1.0,
            "num_return_sequences": samples,
        }
        if temperature > 0:
            options |= {"temperature": temperature, "top_p": top_p}
        flat = self._generate(prompts, **options)
        return [flat[i * samples : (i + 1) * samples] for i in range(len(prompts))]

    def _generate(self, prompts: list[str], **options: Any) -> list[str]:  # ruff: ignore[any-type] - passed on to generate
        texts = [
            self._tokenizer.apply_chat_template(
                chat_messages(
                    prompt, single_turn=self._single_turn, version=self._version
                ),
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
                    **batch,
                    max_new_tokens=self._max_new_tokens,
                    **options,
                )
        except self._torch.cuda.OutOfMemoryError as error:
            raise GenerationOutOfMemoryError from error
        except RuntimeError as error:
            if not any(marker in str(error) for marker in _ALLOCATION_FAILURES):
                raise
            raise GenerationOutOfMemoryError from error
        new_tokens = generated[:, batch["input_ids"].shape[1] :]
        return cast(
            "list[str]",
            self._tokenizer.batch_decode(new_tokens, skip_special_tokens=True),
        )


def chat_messages(
    prompt: str, *, single_turn: bool, version: str = DEFAULT_PROMPT_VERSION
) -> list[dict[str, str]]:
    """Build the turns the eval sends.

    single_turn puts the system text in the user turn, as train-raw.jsonl does.
    """
    system = SYSTEM_PROMPTS[version]
    if single_turn:
        return [{"role": "user", "content": f"{system}\n\n{prompt}"}]
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": prompt},
    ]


def generate_split[T](
    generate: Callable[[list[str]], list[T]], prompts: list[str]
) -> tuple[list[T | None], int]:
    """Halve the batch on out-of-memory and say the smallest size that worked.

    None marks a lone prompt that still fails. It reports no size, so one bad
    prompt never shrinks the batches after it.
    """
    try:
        return list(generate(prompts)), len(prompts)
    except GenerationOutOfMemoryError:
        if len(prompts) == 1:
            return [None], sys.maxsize
    middle = len(prompts) // 2
    first, first_size = generate_split(generate, prompts[:middle])
    second, second_size = generate_split(generate, prompts[middle:])
    merged = first + second
    if None in merged:
        return merged, sys.maxsize
    return merged, min(first_size, second_size)


def finished(
    output: Path, dtype: str = "float16", vote: str = ""
) -> set[tuple[str, int]]:
    """Read the keys already written, dropping a last line cut off by a killed run.

    Rows without a dtype come from the float16 Kaggle run. Another precision is refused.
    Rows without a vote come from a greedy run. Another vote setting is refused too.
    """
    if not output.exists():
        return set()
    lines = output.read_text(encoding="utf-8").splitlines()
    try:
        _ = json.loads(lines[-1]) if lines else None
    except json.JSONDecodeError:
        _ = lines.pop()
        _ = output.write_text(
            "".join(f"{x}\n" for x in lines), encoding="utf-8", newline="\n"
        )
    rows = [json.loads(line) for line in lines]
    for row in rows:
        if row.get("dtype", "float16") != dtype:
            msg = f"{output.name} holds {row.get('dtype', 'float16')} rows, not {dtype}"
            raise ValueError(msg)
        if row.get("vote", "") != vote:
            have = row.get("vote", "") or "none"
            msg = f"{output.name} holds vote {have} rows, not {vote or 'none'}"
            raise ValueError(msg)
    return {(row["language"], row["id"]) for row in rows}


@dataclass(frozen=True)
class RunOptions:
    keep_raw: bool = False
    bare_sql: bool = False
    dtype: str = "float16"
    prompt_version: str = DEFAULT_PROMPT_VERSION
    sampler: Callable[[list[str]], list[list[str]]] | None = None
    vote: str = ""


def _lines(
    q: Question, texts: list[str] | None, options: RunOptions, seconds: float, size: int
) -> tuple[str, str]:
    """Score one question and return its predictions line and its candidates line."""
    found = [extract_sql(x, bare=options.bare_sql) for x in texts or []]
    chosen = choose(q.db_path, found) if q.language == BIRD else 0
    prediction = found[chosen] if found else ""
    row: dict[str, str | int | float | bool | None] = {
        "id": q.id,
        "language": q.language,
        "prediction": prediction,
        "gold": q.gold,
        "correct": (bird_match if q.language == BIRD else execution_match)(
            q.db_path, prediction, q.gold
        ),
        "seconds": seconds,
        "batch_size": size,
        "dtype": options.dtype,
    }
    if options.vote:
        row["vote"] = options.vote
    if options.keep_raw and options.sampler is None:
        row["raw"] = None if texts is None else texts[0]
    if texts is None:
        row["error"] = "oom"
    candidates = {
        "id": q.id,
        "language": q.language,
        "chosen": chosen,
        "candidates": found,
    }
    return (
        json.dumps(row, ensure_ascii=False) + "\n",
        json.dumps(candidates, ensure_ascii=False) + "\n",
    )


def run(
    questions: list[Question],
    generate: Callable[[list[str]], list[str]],
    output: Path,
    batch_size: int,
    options: RunOptions = RunOptions(),
) -> None:
    """Generate and score in batches, appending each batch to the output file.

    A sampler returns several candidates per prompt. The vote keeps one as the
    prediction and the whole set goes to the candidates file beside the output.
    """
    audit = output.with_name(output.name.replace("predictions-", "candidates-", 1))
    done = finished(output, options.dtype, options.vote)
    pending = [q for q in questions if (q.language, q.id) not in done]
    schemas: dict[Path, str] = {}
    start = 0
    while start < len(pending):
        batch = pending[start : start + batch_size]
        start += len(batch)
        for q in batch:
            if q.db_path not in schemas:
                schemas[q.db_path] = schema_of(q.db_path, options.prompt_version)
        prompts = [
            build_prompt(schemas[q.db_path], q.question, q.evidence) for q in batch
        ]
        began = time.perf_counter()
        if options.sampler is None:
            singles, worked = generate_split(generate, prompts)
            outputs = [None if text is None else [text] for text in singles]
        else:
            outputs, worked = generate_split(options.sampler, prompts)
        if worked < len(batch):
            batch_size = min(batch_size, worked)
        per_question = (time.perf_counter() - began) / len(batch)
        pairs = [
            _lines(q, texts, options, per_question, batch_size)
            for q, texts in zip(batch, outputs, strict=True)
        ]
        if options.sampler is not None:
            with audit.open("a", encoding="utf-8", newline="\n") as file:
                file.writelines(pair[1] for pair in pairs)
        with output.open("a", encoding="utf-8", newline="\n") as file:
            file.writelines(pair[0] for pair in pairs)


def check_paths(
    model: Path | None,
    resume: Path | None,
    extra: list[str],
    bird: Path | None = None,
) -> None:
    """Fail before any download when an input path is missing or malformed."""
    bad = [x for x in extra if "=" not in x]
    if bad:
        msg = f"--extra needs LANG=FILE, got {bad[0]}"
        raise ValueError(msg)
    empty = [x for x in extra if not x.partition("=")[2]]
    if empty:
        msg = f"--extra needs LANG=FILE, got {empty[0]}"
        raise ValueError(msg)
    wanted = [model, resume, bird, *(Path(x.partition("=")[2]) for x in extra)]
    for path in wanted:
        if path is not None and not path.exists():
            root = Path("/kaggle/input")
            seen = (
                sorted(str(p) for p in root.glob("*/*") if p.is_dir())
                + sorted(str(p) for p in root.glob("*/*/*") if p.is_dir())
                if root.exists()
                else []
            )
            msg = f"{path} does not exist. Under /kaggle/input: {seen}"
            raise FileNotFoundError(msg)


def hub_id(value: str) -> str:
    if not value.strip():
        msg = "a Hub model id cannot be empty"
        raise argparse.ArgumentTypeError(msg)
    return value


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("--batch-size", type=int, default=16)
    source = parser.add_mutually_exclusive_group()
    _ = source.add_argument("--model", type=Path, help="adapter or full model dir")
    _ = source.add_argument(
        "--hub-model", type=hub_id, help="Hugging Face causal LM id"
    )
    _ = parser.add_argument(
        "--languages", type=lambda x: tuple(x.split(",")), default=LANGUAGES
    )
    _ = parser.add_argument(
        "--extra",
        action="append",
        default=[],
        help="LANG=FILE, a local Spider dev file",
    )
    _ = parser.add_argument(
        "--single-turn",
        action="store_true",
        help="send the system text inside the user turn, as a raw-trained model saw it",
    )
    _ = parser.add_argument(
        "--limit",
        type=int,
        help="score only N question indices, the same in every language and run",
    )
    _ = parser.add_argument(
        "--bird",
        type=Path,
        help="BIRD dev folder (dev.json, dev_databases): score it instead of Spider",
    )
    _ = parser.add_argument(
        "--keep-raw",
        action="store_true",
        help="write the raw decoded output into each row as raw",
    )
    _ = parser.add_argument(
        "--bare-sql",
        action="store_true",
        help="accept an answer with no fenced block as the SQL",
    )
    _ = parser.add_argument(
        "--dtype",
        choices=("float16", "bfloat16"),
        default="float16",
        help="weight precision; float16 is what the Kaggle T4 runs",
    )
    _ = parser.add_argument(
        "--prompt-version",
        choices=sorted(SYSTEM_PROMPTS),
        default=DEFAULT_PROMPT_VERSION,
    )
    _ = parser.add_argument(
        "--vote",
        type=int,
        help="BIRD only: sample N candidates per question and keep the majority result",
    )
    _ = parser.add_argument("--temperature", type=float, default=0.8)
    _ = parser.add_argument("--top-p", type=float, default=0.95)
    _ = parser.add_argument("--resume", type=Path, help="partial predictions file")
    _ = parser.add_argument("--output", type=Path, default=Path("/kaggle/working"))
    _ = parser.add_argument(
        "--data", type=Path, default=Path(tempfile.gettempdir()) / "multispider"
    )
    args = parser.parse_args(argv)
    check_paths(args.model, args.resume, args.extra, args.bird)
    local = {k: Path(v) for k, _, v in (x.partition("=") for x in args.extra)}
    languages = (*args.languages, *(x for x in local if x not in args.languages))
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if args.vote is not None and (args.vote < 1 or not args.bird):
        parser.error("--vote needs a count of at least 1 and --bird")
    if args.vote is not None and args.vote > 1 and args.temperature <= 0:
        parser.error("--vote above 1 needs a --temperature above 0")
    questions = (
        load_bird(args.bird)
        if args.bird
        else load_questions(args.data, languages, local)
    )
    if args.limit is not None:
        questions = limit_questions(questions, args.limit)
    args.output.mkdir(parents=True, exist_ok=True)
    name = (
        args.model.name
        if args.model
        else args.hub_model.replace("/", "--")
        if args.hub_model
        else "base"
    )
    output = args.output / f"predictions-{name}.jsonl"
    if args.resume:
        if args.resume.name != output.name:
            msg = f"{args.resume.name} is not the predictions file of {output.name}"
            raise ValueError(msg)
        if not output.exists():
            _ = shutil.copyfile(args.resume, output)
    generator = Generator(
        args.model,
        single_turn=args.single_turn,
        hub_model=args.hub_model,
        dtype=args.dtype,
        prompt_version=args.prompt_version,
    )
    run(
        questions,
        generator,
        output,
        args.batch_size,
        RunOptions(
            keep_raw=args.keep_raw,
            bare_sql=args.bare_sql,
            dtype=args.dtype,
            prompt_version=args.prompt_version,
            vote=""
            if args.vote is None
            else f"{args.vote}@{args.temperature}/{args.top_p}",
            sampler=None
            if args.vote is None
            else partial(
                generator.sample,
                samples=args.vote,
                temperature=args.temperature,
                top_p=args.top_p,
            ),
        ),
    )


if __name__ == "__main__":
    main()
