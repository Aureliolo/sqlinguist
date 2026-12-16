"""Write the Hugging Face model card for the tuned model, with its two charts.

Usage: sqlpilot-card BASE_JSONL TUNED_JSONL --dev-json DEV_EN --training TRAINING_JSON
       --hf-dataset ID --license ID --model-id ID --out DIR [--machine-made it,hi]
       [--adapter] [--single-turn] [--base-single-turn] [--other LABEL=PATH]
       [--code-url URL] [--demo-url URL] [--notebook-url URL]
       [--adapter-subfolder NAME] [--dataset-card README] [--format-check JSONL]
       [--other-hub LABEL=HUB_ID] [--extra-citations BIB]
       [--ablation LABEL=PATH --ablation-note LABEL=TEXT] [--bird LABEL=PATH]
       [--bird-dev DEV_JSON --bird-overlap DB_ID] [--bird-trained] [--bird-note TEXT]
       [--hardware TEXT] [--other-prompt-version V] [--previous LABEL]
TRAINING_JSON is a dict. The keys method, rank, alpha, epochs, learning_rate, steps,
batch_size, max_length, scheduler, dropout, filters, target_modules, rows, hardware,
platform and selection are printed when present. The optional keys source and
requirements add a sentence to the training data paragraph and the usage
section. The key train_file is required: it
names a JSONL file of training rows with a db_id each (and a language where known),
relative to TRAINING_JSON's folder, checked against the dev databases. The card is
refused when the rows are empty or share a database with dev.
--other LABEL=PATH adds a predictions file of another model to a comparison table.
--ablation LABEL=PATH adds an ablation model scored on the same full dev sets, and
--ablation-note LABEL=TEXT says how it differs (one note per ablation).
--bird LABEL=PATH adds a BIRD dev predictions file as one row of a separate BIRD
section. BIRD rows never enter the pooled or per-language numbers.
--bird-overlap DB_ID (repeatable, needs --bird-dev, the BIRD dev.json whose order the
prediction ids follow) names dev databases the training data touched, and each BIRD
row then also shows accuracy without them. --bird-trained says the tuned model was
trained on the filtered BIRD train set.
--other-hub LABEL=HUB_ID names the Hub model behind an --other label, for a link and
its reproduce command. --format-check is the base scored in the other prompt format.
--extra-citations is a BibTeX file added to the citations.
--dataset-card names the dataset README whose front matter gives the data licence.
--hardware replaces 'on a Kaggle T4' in the scoring text. --previous marks an
--ablation label as the previous release of the model. --other-prompt-version says the
--other models were scored with another prompt version. --bird-dev also checks that no
BIRD dev database is in the training rows. The optional training key data_notes is a
list of paragraphs added to the training data section. Training rows that all carry a
source (and a licence) add a table of sources.
"""

import argparse
import json
import re
import statistics
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from collections.abc import Sequence

from sqlpilot.pilot import (
    BIRD,
    DEFAULT_PROMPT_VERSION,
    MODEL_ID,
    SYSTEM_PROMPTS,
    VALUE_CHARS,
    VALUES_PER_COLUMN,
    build_prompt,
    hub_id,
    read_dev,
)
from sqlpilot.release import DEV_NAMES
from sqlpilot.spiderdata import db_ids_of
from sqlpilot.summary import (
    BASELINE,
    Difference,
    HardnessRow,
    Prediction,
    accuracy_interval,
    by_hardness,
    compare,
    load,
    load_hardness,
    order,
    percent,
    pooled,
    shared,
    signed,
)

TRAINING_KEYS = (
    ("method", "Method"),
    ("rank", "LoRA rank"),
    ("alpha", "LoRA alpha"),
    ("dropout", "LoRA dropout"),
    ("target_modules", "LoRA target modules"),
    ("epochs", "Epochs"),
    ("steps", "Steps"),
    ("batch_size", "Batch size"),
    ("max_length", "Maximum sequence length"),
    ("learning_rate", "Learning rate"),
    ("scheduler", "Learning rate scheduler"),
    ("rows", "Training rows"),
    ("hardware", "Hardware"),
    ("platform", "Platform"),
    ("selection", "Iteration chosen by"),
    ("filters", "Data filters"),
)
SCORING = (
    "Scores are execution accuracy (EX): the share of questions where the generated"
    " query returns the same rows as Spider's gold query on the original Spider"
    " database, following the execution check of Spider's test-suite-sql-eval. They"
    " are not test-suite accuracy, which also runs every query on extra generated"
    " databases. The answer is the last fenced SQL block, cut at its first statement."
    " Decoding is batched FP16 greedy with thinking off, {hardware}. Changes are"
    " {name} minus {base}, with a paired bootstrap 95% interval{shared}."
)
DEFAULT_HARDWARE = "on a Kaggle T4"
SAME_PROMPT = "Both models got the same prompt."
POOLED_NOTE = (
    "The interval of the pooled row is drawn by resampling whole questions across"
    " languages. Intervals are not adjusted for testing {count} languages."
)
SCORER_PATH = "/blob/main/src/sqlpilot/execacc.py"
PROMPT_DIFFERS = (
    "The base and tuned models were each prompted in a different format (the system"
    " text in its own turn or inside the user turn), so a change mixes the effect of"
    " tuning with the effect of that format."
)
SINGLE_TURN_NOTE = (
    "The system text goes inside the user turn. The user turn is the system text,"
    " a blank line, then the schema and question."
)
SYSTEM_TURN_NOTE = (
    "The system text is the system turn. The user turn is the schema and question."
)
SCHEMA_NOTE = (
    "Pass the raw CREATE TABLE statements of your database, as the eval did."
    " Training and scoring always used 'Hint: None'. Hints are untested."
)
SCHEMA_NOTE_BIRD = (
    "Pass the raw CREATE TABLE statements of your database, as the eval did."
    " Spider training and scoring used 'Hint: None'. BIRD training and scoring used"
    " the question evidence as the hint."
)
ANSWER_NOTE = (
    "The model nearly always answers with one query in a sql code block. Take the"
    " last block. The scorer cuts at the first statement end outside quotes, and the"
    " snippet cuts at the first semicolon."
)
INTENDED_USE = (
    "Analytics questions over SQLite schemas like Spider's, asked by people who can"
    " read SQL. Run generated SQL with read-only access. The model was not trained to"
    " refuse writes or deletes."
)
PORTUGUESE_NOTE = (
    "Portuguese (pt) comes from spider-pt (Marchanjo/spider-pt), machine translation"
    " plus manual revision."
)
MACHINE_NOTE = (
    "{verb} our own machine translation{plural} of Spider dev, made with Adaption's"
    " Adaptive Data, the same service that translated the training rows."
)
ENGLISH_NOTE = "English (en) is MultiSpider's dev_en, identical to Spider dev."
MULTISPIDER_NOTE = (
    "{languages} {verb} from MultiSpider (Dou et al., 2023), the with_English_value"
    " variant: gold SQL, schema and values stay English, and the questions are"
    " human post-edited."
)
BIBTEX = """\
@inproceedings{yu-etal-2018-spider,
    title = "{S}pider: A Large-Scale Human-Labeled Dataset for Complex and
      Cross-Domain Semantic Parsing and Text-to-{SQL} Task",
    author = "Yu, Tao and Zhang, Rui and Yang, Kai and Yasunaga, Michihiro and
      Wang, Dongxu and Li, Zifan and Ma, James and Li, Irene and Yao, Qingning and
      Roman, Shanelle and Zhang, Zilin and Radev, Dragomir",
    booktitle = "Proceedings of the 2018 Conference on Empirical Methods in
      Natural Language Processing",
    year = "2018",
    address = "Brussels, Belgium",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/D18-1425/",
    doi = "10.18653/v1/D18-1425",
    pages = "3911--3921"
}

@inproceedings{dou2023multispider,
    title = {{MultiSpider}: Towards Benchmarking Multilingual Text-to-{SQL}
      Semantic Parsing},
    author = {Dou, Longxu and Gao, Yan and Pan, Mingyang and Wang, Dingzirui and
      Che, Wanxiang and Zhan, Dechen and Lou, Jian-Guang},
    booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
    volume = {37},
    number = {11},
    pages = {12745--12753},
    year = {2023},
    doi = {10.1609/aaai.v37i11.26499}
}"""
NAME = "SQLinguist-4B"
BASE = MODEL_ID.rpartition("/")[2]
WEIGHT_LICENCES = {"apache-2.0": "Apache-2.0, kept from Qwen3.5-4B"}
ADAPTER_CLASS_NOTE = (
    "PEFT needs the base class the adapter was trained on, which for Qwen3.5-4B is"
    " AutoModelForImageTextToText. The merged model is a plain causal LM checkpoint,"
    " so it loads with AutoModelForCausalLM."
)
GOLD_HABITS = (
    "Execution accuracy rewards matching Spider's gold query habits (for example"
    " grouping by a name, or > against >=). Part of the gain is learning those"
    " habits, and some answers marked wrong are reasonable."
)
MULTISPIDER = "dreamerdeo/multispider"
PORTUGUESE = "Marchanjo/spider-pt"
MULTISPIDER_LANGUAGES = ("en", "de", "es", "fr", "ja", "zh", "vi")
DATASET_ID = re.compile(r"[A-Za-z0-9][\w.-]*(/[\w.-]+)?")
LICENSE_ID = re.compile(r"[A-Za-z0-9][\w.-]*")
SIZE = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)[bB]\b")


def language_name(language: str, *, script: bool = True) -> str:
    name = DEV_NAMES.get(language, language)
    base, _, found = name.removesuffix(")").partition(" (")
    return (
        f"{base} ({language}, {found})" if found and script else f"{base} ({language})"
    )


def _script_once(text: str, languages: list[str]) -> str:
    """Keep a language's script note at its first mention only."""
    for x in languages:
        head, found, tail = text.partition(language_name(x))
        short = language_name(x, script=False)
        text = head + found + tail.replace(language_name(x), short)
    return text


def _quoted(value: str) -> str:
    return json.dumps(value)


def join_names(names: list[str]) -> str:
    return " and ".join([", ".join(names[:-1]), names[-1]] if len(names) > 1 else names)


def _are(names: list[str]) -> str:
    return "is" if len(names) == 1 else "are"


def _value(value: object) -> str:
    if isinstance(value, float):
        return re.sub(r"e([+-])0*(\d)", r"e\1\2", f"{value:g}")
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, list):
        return ", ".join(str(x) for x in cast("list[object]", value))
    return str(value)


def _languages(predictions: list[Prediction]) -> list[str]:
    found = list(dict.fromkeys(p["language"] for p in predictions))
    return sorted(found, key=lambda language: language != BASELINE)


def _same_questions(predictions: list[Prediction], languages: list[str]) -> None:
    """Refuse languages with different ids: the chart would re-score them."""
    ids = {x: {p["id"] for p in predictions if p["language"] == x} for x in languages}
    union = {i for found in ids.values() for i in found}
    short = [x for x in languages if ids[x] != union]
    if short:
        msg = f"languages answered different questions: {', '.join(short)}"
        raise ValueError(msg)


def _known_sources(languages: list[str], machine_made: tuple[str, ...]) -> None:
    known = {*MULTISPIDER_LANGUAGES, "pt", *machine_made}
    if unknown := [x for x in languages if x not in known]:
        msg = f"no known source for languages: {', '.join(unknown)}"
        raise ValueError(msg)


def _table(header: list[str], lines: list[list[str]]) -> list[str]:
    return [
        "| " + " | ".join(header) + " |",
        "|" + " --- |" * len(header),
        *("| " + " | ".join(line) + " |" for line in lines),
    ]


def _score(accuracy: float, questions: int) -> str:
    return f"{percent(accuracy)} ({round(accuracy * questions)})"


def _change(first: float, second: float, interval: tuple[float, float]) -> list[str]:
    return [
        signed(second - first),
        f"[{signed(interval[0])}, {signed(interval[1])}]",
    ]


def provenance(languages: list[str], machine_made: tuple[str, ...]) -> list[str]:
    multi = [x for x in MULTISPIDER_LANGUAGES if x in languages and x != "en"]
    machine = [x for x in languages if x in machine_made]
    parts = [
        ENGLISH_NOTE if "en" in languages else "",
        MULTISPIDER_NOTE.format(
            languages=join_names([language_name(x) for x in multi]),
            verb="comes" if len(multi) == 1 else "come",
        )
        if multi
        else "",
        PORTUGUESE_NOTE if "pt" in languages else "",
        f"{join_names([language_name(x) for x in machine])} "
        + MACHINE_NOTE.format(
            verb=_are(machine),
            plural="" if len(machine) == 1 else "s",
        )
        if machine
        else "",
        "All sets build on Spider (Yu et al., 2018).",
    ]
    return ["## Test sets", "", " ".join(x for x in parts if x), ""]


def _dataset(
    language: str, hf_dataset: str, machine_made: tuple[str, ...]
) -> list[str]:
    if language in machine_made:
        name = f"Spider dev {language} (machine-translated)"
        return [
            f"      name: {name}",
            f"      type: {_quoted(hf_dataset)}",
            f"      config: dev_{language}",
        ]
    if language == "pt":
        return [f"      name: Spider dev {language}", f"      type: {PORTUGUESE}"]
    return [
        f"      name: Spider dev {language}",
        f"      type: {MULTISPIDER}",
        "      config: with_English_value",
        "      split: dev",
    ]


def _front_matter(
    languages: list[str],
    accuracy: dict[str, float],
    options: CardOptions,
) -> list[str]:
    hf_dataset, licence = options.hf_dataset, options.licence
    for value, pattern in ((hf_dataset, DATASET_ID), (licence, LICENSE_ID)):
        if not pattern.fullmatch(value):
            msg = f"not a valid front matter id: {value!r}"
            raise ValueError(msg)
    adapter = options.adapter
    lines = [
        "---",
        f"base_model: {MODEL_ID}",
        f"license: {_quoted(licence)}",
        "language:",
        *(f"- {_quoted(language)}" for language in languages),
        "datasets:",
        f"- {_quoted(hf_dataset)}",
        "tags:",
        "- text-to-sql",
        "- sql",
        "- multilingual",
        *(["- lora"] if adapter else []),
        "pipeline_tag: text-generation",
        f"library_name: {'peft' if adapter else 'transformers'}",
        "model-index:",
        f"- name: {NAME}",
        "  results:",
    ]
    for language in languages:
        lines += [
            "  - task:",
            "      type: text-generation",
            "    dataset:",
            *_dataset(language, hf_dataset, options.machine_made),
            "    metrics:",
            "    - type: accuracy",
            "      name: execution accuracy",
            f"      value: {round(100 * accuracy[language], 1)}",
        ]
    return [*lines, "---", ""]


def _links(options: CardOptions) -> list[str]:
    links = (
        ("Code", options.code_url),
        ("Demo", options.demo_url),
        ("Notebook", options.notebook_url),
    )
    found = [f"- {label}: {url}" for label, url in links if url]
    return [*found, ""] if found else []


def _schema_snippet(version: str) -> list[str]:
    """Write the card's schema_of so it builds the text the pilot builds."""
    head = [
        "def schema_of(db_path):",
        '    db = sqlite3.connect(f"file:{db_path}?mode=ro&immutable=1", uri=True)',
        '    rows = db.execute("SELECT name, sql FROM sqlite_master"',
        "                      \" WHERE type = 'table'\"",
        '                      " AND sql IS NOT NULL").fetchall()',
    ]
    if version == "v1":
        return [
            *head,
            '    return "\\n\\n".join(sql for _, sql in rows).replace("\\r\\n", "\\n")',
        ]
    return [
        "def quote(name):",
        "    return '\"' + name.replace('\"', '\"\"') + '\"'",
        "",
        "",
        "def show(value):",
        "    if isinstance(value, bytes):",
        '        return "<blob>"',
        "    if isinstance(value, str):",
        f'        return "\'" + " ".join(value[:{VALUE_CHARS}].split()) + "\'"',
        "    return str(value)",
        "",
        "",
        "def example_values(db, table):",
        "    lines = []",
        '    info = db.execute(f"PRAGMA table_info({quote(table)})").fetchall()',
        "    for _, column, *_ in info:",
        '        query = f"SELECT DISTINCT {quote(column)} FROM {quote(table)}"',
        '        query += f" WHERE {quote(column)} IS NOT NULL"',
        f'        query += " LIMIT {VALUES_PER_COLUMN}"',
        "        try:",
        "            found = db.execute(query).fetchall()",
        "        except sqlite3.Error:",
        "            continue",
        "        shown = [show(v) for (v,) in found]",
        "        if shown:",
        "            lines.append(f\"-- {column}: {', '.join(shown)}\")",
        "    return lines",
        "",
        "",
        *head,
        '    return "\\n\\n".join(',
        '        "\\n".join([sql.replace("\\r\\n", "\\n"), *example_values(db, name)])',
        "        for name, sql in rows",
        "    )",
    ]


def _usage(options: CardOptions, training: dict[str, Any]) -> list[str]:
    model_id, adapter = options.model_id, options.adapter
    template = build_prompt("{schema}", "{question}")
    load_lines = (
        [
            "model = AutoModelForImageTextToText.from_pretrained(",
            f'    "{MODEL_ID}", dtype=torch.float16, device_map="auto"',
            ")",
            f'model = PeftModel.from_pretrained(model, "{model_id}")',
        ]
        if adapter
        else [
            "model = AutoModelForCausalLM.from_pretrained(",
            f'    "{model_id}", dtype=torch.float16, device_map="auto"',
            ")",
        ]
    )
    tokenizer_id = MODEL_ID if adapter else model_id
    messages = (
        ['messages = [{"role": "user", "content": f"{SYSTEM_PROMPT}\\n\\n{prompt}"}]']
        if options.single_turn
        else [
            'messages = [{"role": "system", "content": SYSTEM_PROMPT},',
            '            {"role": "user", "content": prompt}]',
        ]
    )
    requirements = training.get("requirements")
    return [
        "## How to use",
        "",
        *([f"Requirements: {requirements}", ""] if requirements else []),
        SINGLE_TURN_NOTE if options.single_turn else SYSTEM_TURN_NOTE,
        "",
        "````python",
        "import re",
        "import sqlite3",
        "",
        "import torch",
        *(["from peft import PeftModel"] if adapter else []),
        (
            "from transformers import AutoModelForImageTextToText, AutoTokenizer"
            if adapter
            else "from transformers import AutoModelForCausalLM, AutoTokenizer"
        ),
        "",
        f'SYSTEM_PROMPT = """{SYSTEM_PROMPTS[options.prompt_version]}"""',
        f"USER_TEMPLATE = {template!r}",
        "",
        "",
        *_schema_snippet(options.prompt_version),
        "",
        "",
        f'tokenizer = AutoTokenizer.from_pretrained("{tokenizer_id}")',
        *load_lines,
        "",
        "# Example: schema_of() of Spider's concert_singer database and the question",
        '# "How many singers do we have?" give the answer SELECT count(*) FROM singer',
        'prompt = USER_TEMPLATE.format(schema=schema_of("db.sqlite"), question="...")',
        *messages,
        "text = tokenizer.apply_chat_template(",
        "    messages, tokenize=False, add_generation_prompt=True,",
        "    enable_thinking=False,",
        ")",
        'inputs = tokenizer(text, return_tensors="pt").to(model.device)',
        "output = model.generate(**inputs, max_new_tokens=2048, do_sample=False)",
        "new = output[0, inputs.input_ids.shape[1] :]",
        "answer = tokenizer.decode(new, skip_special_tokens=True)",
        'blocks = re.findall(r"```[a-zA-Z]*\\r?\\n(.*?)```", answer, re.DOTALL)',
        'print(blocks[-1].split(";")[0].strip() if blocks else answer)',
        "````",
        "",
        SCHEMA_NOTE_BIRD if options.bird_trained else SCHEMA_NOTE,
        "",
        ANSWER_NOTE,
        "",
        *_adapter_only(options),
    ]


def _adapter_only(options: CardOptions) -> list[str]:
    if not options.adapter_subfolder:
        return []
    return [
        "### LoRA adapter only",
        "",
        ADAPTER_CLASS_NOTE,
        "",
        "```python",
        "from peft import PeftModel",
        "from transformers import AutoModelForImageTextToText",
        "",
        "model = AutoModelForImageTextToText.from_pretrained(",
        f'    "{MODEL_ID}", dtype="auto"',
        ")",
        f'model = PeftModel.from_pretrained(model, "{options.model_id}",',
        f'                                  subfolder="{options.adapter_subfolder}")',
        "```",
        "",
    ]


def _training(training: dict[str, Any]) -> list[str]:
    items = [(label, training[key]) for key, label in TRAINING_KEYS if key in training]
    if not items:
        return []
    return [
        "## Training",
        "",
        *(f"- {label}: {_value(value)}" for label, value in items),
        "",
    ]


def _train_rows(training: dict[str, Any], folder: Path) -> list[dict[str, Any]]:
    if "train_file" not in training:
        msg = "training JSON needs train_file for the contamination check"
        raise ValueError(msg)
    path = folder / training["train_file"]
    rows = [
        cast("dict[str, Any]", json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        msg = f"no training rows in {path}"
        raise ValueError(msg)
    return rows


def _disjoint(
    dev_json: Path, rows: list[dict[str, Any]], bird_dev: frozenset[str] = frozenset()
) -> str:
    """Return the no-shared-database sentence, or raise on a shared database."""
    train = {row["db_id"] for row in rows}
    dev = db_ids_of(dev_json)
    if found := (train & dev) | (train & bird_dev):
        msg = f"train and dev sets share databases: {', '.join(sorted(found))}"
        raise ValueError(msg)
    bird = (
        f" Nor does any of the {len(bird_dev)} BIRD dev databases." if bird_dev else ""
    )
    return (
        f"None of the {len(dev)} dev databases appears in the training rows"
        f" ({len(train)} training databases, checked when this card was written).{bird}"
    )


SOURCE_NAMES = {"spider": "Spider", "bird": "BIRD", "synsql": "SynSQL-2.5M"}


def _source_table(rows: list[dict[str, Any]]) -> list[str]:
    """One line per source of the manifest rows, with its licence and sizes."""
    found = Counter(str(row["source"]) for row in rows)
    lines = [
        [
            SOURCE_NAMES.get(source, source),
            ", ".join(
                sorted(
                    {row.get("licence", "") for row in rows if row["source"] == source}
                    - {""}
                )
            ),
            f"{count:,}",
            str(len({row["db_id"] for row in rows if row["source"] == source})),
        ]
        for source, count in found.most_common()
    ]
    return [*_table(["Source", "Licence", "Rows", "Databases"], lines), ""]


def _training_data(
    rows: list[dict[str, Any]],
    training: dict[str, Any],
    hf_dataset: str,
    *,
    bird_trained: bool = False,
) -> str:
    counts = Counter(row["language"] for row in rows if "language" in row)
    languages = sorted(counts, key=lambda language: (language != BASELINE, language))
    source = str(training.get("source", "")).rstrip(".")
    sources = "Spider and BIRD" if bird_trained else "Spider"
    named = join_names([
        SOURCE_NAMES.get(x, x)
        for x, _ in Counter(
            str(row["source"]) for row in rows if "source" in row
        ).most_common()
    ])
    parts = [
        (
            f"The model was trained on {len(rows):,} rows from"
            f" {len({row['db_id'] for row in rows})} {named or sources}"
            " train databases."
        ),
        f"Source: {source}." if source else "",
        f"Data: [{hf_dataset}](https://huggingface.co/datasets/{hf_dataset}).",
        f"Training and test sets both come from {sources}, so the gains are in-domain.",
    ]
    table = [
        "<details>",
        "<summary>Rows per language</summary>",
        "",
        *_table(
            ["Language", "Rows"],
            [[language_name(x), f"{counts[x]:,}"] for x in languages],
        ),
        "",
        "</details>",
    ]
    text = " ".join(x for x in parts if x)
    return "\n\n".join([
        text,
        *(
            ["\n".join(_source_table(rows))]
            if all("source" in row for row in rows)
            else []
        ),
        *training.get("data_notes", []),
        *(["\n".join(table)] if languages else []),
    ])


def _limitations(
    languages: list[str],
    machine_made: tuple[str, ...],
    disjoint: str,
    *,
    bird: bool = False,
) -> list[str]:
    machine = [x for x in languages if x in machine_made]
    measured = "Spider and BIRD dev" if bird else "Spider only"
    public = "Spider dev and BIRD dev have" if bird else "Spider dev has"
    lines = ["## Limitations and contamination", "", disjoint, ""]
    if machine:
        lines += [
            (
                f"The test sets for {join_names(list(map(language_name, machine)))} are"
                " machine-translated Spider dev questions, not checked by people."
                " Their scores are reported apart and may differ from scores on"
                " human-written questions."
            ),
            "",
            (
                "The training rows and these test sets were translated by the same"
                " service, Adaption's Adaptive Data, so the gain on them may partly"
                " reflect matching that translation style. The MultiSpider and"
                " spider-pt sets are the stronger evidence."
            ),
            "",
        ]
    return [
        *lines,
        GOLD_HABITS,
        "",
        (
            f"The model was measured on {measured}, with SQLite databases only."
            " Other schemas, other SQL dialects and other benchmarks are untested."
        ),
        "",
        (
            f"{public} been public for years and may be in the base model's"
            " pretraining. That affects base and tuned alike."
        ),
        "",
    ]


USER = "YOUR_KAGGLE_USER"


def _extras(languages: Sequence[str], options: CardOptions) -> list[str]:
    return [
        f"--extra {x}=/kaggle/input/ours/dev_{x}.jsonl"
        for x in languages
        if x in options.machine_made
    ]


def _push(slug: str, *flags: str) -> str:
    return " ".join([f"uv run pilot-kaggle push --user {USER} --slug {slug}", *flags])


def _version_flag(options: CardOptions, version: str = "") -> list[str]:
    return [f"--prompt-version {version or options.prompt_version}"]


def _other_slug(label: str) -> str:
    return "sqlpilot-" + re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")


def _other_commands(options: CardOptions) -> list[str]:
    """Push and pull commands for each --other model that names a Hub id."""
    found = dict(options.others)
    lines: list[str] = []
    for label, hub in options.other_hubs:
        covered = list(dict.fromkeys(p["language"] for p in found[label]))
        each = Counter(p["language"] for p in found[label])
        extras = _extras(covered, options)
        slug = _other_slug(label)
        lines += [
            _push(
                slug,
                *([f"--dataset {USER}/ours"] if extras else []),
                f"--hub-model {hub}",
                f"--languages {','.join(covered)}",
                f"--limit {max(each.values())}",
                *extras,
                *_version_flag(options, options.other_prompt_version),
            ),
            f"uv run pilot-kaggle pull --user {USER} --slug {slug} --out out",
        ]
    return lines


def _reproduce(languages: list[str], options: CardOptions) -> list[str]:
    model = "/kaggle/input/tuned"
    if options.adapter_subfolder:
        model += f"/{options.adapter_subfolder}"
    tuned_name = model.rsplit("/", 1)[1]
    extras = _extras(languages, options)
    machine = [x for x in languages if x in options.machine_made]
    ours = [f"--dataset {USER}/ours"] if extras else []
    base = _push(
        "sqlpilot-base",
        *ours,
        *(["--single-turn"] if options.base_single_turn else []),
        *extras,
        *_version_flag(options),
    )
    tuned = _push(
        "sqlpilot-tuned",
        f"--dataset {USER}/tuned",
        *ours,
        f"--model {model}",
        *(["--single-turn"] if options.single_turn else []),
        *extras,
        *_version_flag(options),
    )
    folder = (
        f"the `{options.adapter_subfolder}` folder"
        if options.adapter_subfolder
        else "the files"
    )
    intro = " ".join([
        "From a checkout of the code repository.",
        (
            f"`{USER}/tuned` is a Kaggle dataset holding this model's files:"
            f" download {folder} from https://huggingface.co/{options.model_id}"
            " and upload it as a Kaggle dataset named `tuned`."
        ),
        *([f"`{USER}/ours` holds the machine-made dev files."] if extras else []),
        "`dev_en.json` is MultiSpider's English dev file.",
    ])
    flags = f" --machine-made {','.join(machine)}" if machine else ""
    pair = f"out/predictions-base.jsonl out/predictions-{tuned_name}.jsonl"
    return [
        "## Reproduce",
        "",
        intro,
        "",
        "```",
        base,
        tuned,
        *_other_commands(options),
        f"uv run pilot-kaggle pull --user {USER} --slug sqlpilot-base --out out",
        f"uv run pilot-kaggle pull --user {USER} --slug sqlpilot-tuned --out out",
        f"uv run pilot-summary --compare {pair} --by-hardness dev_en.json",
        f"uv run pilot-charts {pair} --dev-json dev_en.json --out charts{flags}",
        (
            f"uv run pilot-demo {pair} --dev-json dev_en.json --out demo{flags}"
            + "".join(f" --extra {x}=dev_{x}.jsonl" for x in machine)
        ),
        "```",
        "",
    ]


def _data_licence(card: Path) -> str:
    """Read the license key from a dataset card's front matter."""
    text = card.read_text(encoding="utf-8")
    front = re.match(r"---\r?\n(.*?)\r?\n---", text, re.DOTALL)
    found = front and re.search(r"^license:\s*(\S+)\s*$", front[1], re.MULTILINE)
    if not found:
        msg = f"no license in the front matter of {card}"
        raise ValueError(msg)
    return str(found[1]).strip("\"'")


def _licence(options: CardOptions) -> list[str]:
    return [
        "## Licence",
        "",
        f"Weights: {WEIGHT_LICENCES.get(options.licence, options.licence)}.",
        *(
            [
                (
                    f"Training data: released separately under {options.data_licence},"
                    f" as stated on the card of {options.hf_dataset}. The Spider"
                    " questions it comes from are CC BY-SA 4.0."
                )
            ]
            if options.data_licence
            else []
        ),
        "",
    ]


SPEED_GAP = 1.5


def _size(label: str) -> float | None:
    found = SIZE.search(label)
    return float(found[1]) if found else None


def _within_noise(within: list[str]) -> str:
    noun = "changes" if len(within) > 1 else "change"
    cause = "their intervals include" if len(within) > 1 else "its interval includes"
    where = join_names([language_name(x) for x in within])
    return f"The {noun} in {where} {_are(within)} within noise, since {cause} zero."


def _bound(value: float) -> str:
    """Signed points, with two decimals where one would print a signed zero."""
    text = signed(value)
    return f"{100 * value:+.2f}" if text in {"+0.0", "-0.0"} else text


def _reading(
    differences: dict[str, Difference],
    languages: list[str],
    overall: Difference | None,
) -> list[str]:
    """Lead with the pooled change, then say which per-language intervals clear zero."""
    above = [x for x in languages if differences[x].interval[0] > 0]
    below = [x for x in languages if differences[x].interval[1] < 0]
    within = [x for x in languages if x not in above and x not in below]
    sentences: list[str] = []
    if overall:
        verb = "gains" if overall.difference > 0 else "loses"
        low, high = (signed(x) for x in overall.interval)
        lead = (
            f"Across all human-checked languages pooled, tuning {verb}"
            f" {abs(100 * overall.difference):.1f} points, with a 95% interval"
            f" of [{low}, {high}]."
        )
        sentences.append(lead)
    for found, verb, side in ((above, "gains", "above"), (below, "loses", "below")):
        if found:
            points = sorted(abs(100 * differences[x].difference) for x in found)
            low, high = f"{points[0]:.1f}", f"{points[-1]:.1f}"
            span = low if low == high else f"{low} to {high}"
            names = join_names([language_name(x) for x in found])
            plural = "intervals" if len(found) > 1 else "an interval"
            sentences.append(
                f"Tuning {verb} {span} points in {names}, with {plural} {side} zero."
            )
    if within:
        sentences.append(_within_noise(within))
    return [" ".join(sentences), ""]


@dataclass(frozen=True)
class Notes:
    pooled: Difference | None
    trimmed: bool
    format_check: str


def _results(
    differences: dict[str, Difference],
    ordered: list[str],
    options: CardOptions,
    notes: Notes,
) -> list[str]:
    machine_made = options.machine_made
    header = [
        "Language",
        "Questions",
        BASE,
        NAME,
        "Change (points)",
        "95% interval",
        f"Only {BASE} right",
        f"Only {NAME} right",
    ]

    def rows(wanted: list[Difference], names: list[str]) -> list[list[str]]:
        return [
            [
                name,
                str(d.questions),
                _score(d.first_accuracy, d.questions),
                _score(d.second_accuracy, d.questions),
                *_change(d.first_accuracy, d.second_accuracy, d.interval),
                str(d.test.only_first),
                str(d.test.only_second),
            ]
            for d, name in zip(wanted, names, strict=True)
        ]

    human = [x for x in ordered if x not in machine_made]
    machine = [x for x in ordered if x in machine_made]
    pooled_rows = [notes.pooled] if notes.pooled else []
    body = [
        "## Results",
        "",
        *_reading(differences, ordered, notes.pooled),
        _scoring(options.code_url, trimmed=notes.trimmed, hardware=options.hardware),
        "Each score is followed by the number of questions answered correctly.",
        *([POOLED_NOTE.format(count=len(ordered))] if notes.pooled else []),
        *(
            [PROMPT_DIFFERS]
            if options.base_single_turn != options.single_turn
            else [SAME_PROMPT]
        ),
        *([notes.format_check] if notes.format_check else []),
        "",
        *_table(
            header,
            rows(
                [*pooled_rows, *(differences[x] for x in human)],
                [
                    *(["All human-checked languages"] * len(pooled_rows)),
                    *map(language_name, human),
                ],
            ),
        ),
        "",
    ]
    if machine:
        body += [
            "### Machine-translated test sets",
            "",
            "These questions were translated by machine and not checked by people.",
            "",
            *_table(
                header,
                rows(
                    [differences[x] for x in machine], list(map(language_name, machine))
                ),
            ),
            "",
        ]
    return [
        *body,
        (
            "![Change in execution accuracy per language, tuned minus base, with the"
            " paired 95% interval](accuracy.png)"
        ),
        "",
        (
            "Bars: change in accuracy per language, in points. Whiskers: the paired"
            " 95% interval of the change, the same numbers as the table. Hatched bars"
            " are machine-translated."
        ),
        "",
    ]


def _scoring(code_url: str, *, trimmed: bool, hardware: str) -> str:
    scoring = SCORING.format(
        name=NAME,
        base=BASE,
        hardware=hardware or DEFAULT_HARDWARE,
        shared=" over the questions both models answered" if trimmed else "",
    )
    if not code_url:
        return scoring
    return f"{scoring} The scorer is [execacc.py]({code_url.rstrip('/')}{SCORER_PATH})."


def _seconds(predictions: list[Prediction], language: str) -> str:
    found = [p["seconds"] for p in predictions if p["language"] == language]
    return f"{statistics.median(found):.2f}"


def _sized(label: str) -> str:
    size = _size(label)
    return f"{label} ({size:g}B)" if size is not None else label


def plain_name(language: str) -> str:
    return language_name(language, script=False).split(" (")[0]


def _speed(theirs: list[Prediction], ours: list[Prediction]) -> str:
    ratio = statistics.median(p["seconds"] for p in theirs) / statistics.median(
        p["seconds"] for p in ours
    )
    if ratio >= SPEED_GAP:
        return f"answers about {ratio:.0f} times faster"
    if ratio <= 1 / SPEED_GAP:
        return f"answers about {1 / ratio:.0f} times slower"
    return "answers at a similar speed"


def _verdict(label: str, found: dict[str, Difference], names: list[str]) -> str:
    """Ahead, behind or level, claimed per language only as far as its interval goes."""
    verdicts = {
        x: "ahead of"
        if found[x].interval[0] > 0
        else "behind"
        if found[x].interval[1] < 0
        else "level with"
        for x in names
    }
    low, high = (f(found[x].difference for x in names) for f in (min, max))
    spread = (
        signed(low)
        if signed(low) == signed(high)
        else f"{signed(low)} to {signed(high)}"
    )
    kinds = list(dict.fromkeys(verdicts.values()))

    def _languages(kind: str) -> str:
        return join_names([plain_name(x) for x in names if verdicts[x] == kind])

    if len(kinds) > 1:
        parts = [f"{kind} {label} in {_languages(kind)}" for kind in kinds]
        return f"is {', and '.join(parts)} ({spread} points)"
    noise = ", within noise" if kinds[0] == "level with" else ""
    return f"is {kinds[0]} {label}{noise} ({spread} points)"


def _versus(
    options: CardOptions, tuned: list[Prediction], ordered: list[str]
) -> list[str]:
    """One sentence per other model, worded only as far as its intervals allow."""
    sentences: list[str] = []
    for label, predictions in options.others:
        found = {d.language: d for d in compare(predictions, tuned)}
        names = [x for x in ordered if x in found]
        if names:
            speed = _speed(*shared(predictions, tuned))
            reading = _verdict(_sized(label), found, names)
            where = join_names([plain_name(x) for x in names])
            sentences.append(f"On {where}, {_sized(NAME)} {reading}, and {speed}.")
    return [*sentences, ""] if sentences else []


def _prompts(options: CardOptions) -> str:
    if options.other_prompt_version in {"", options.prompt_version}:
        return "with the same prompt and scorer."
    return (
        f"with the same scorer. The other models got prompt version"
        f" {options.other_prompt_version}, which they were scored with first, and"
        f" {NAME} got prompt version {options.prompt_version}."
    )


def _others(
    options: CardOptions, tuned: list[Prediction], ordered: list[str]
) -> list[str]:
    others = options.others
    if not others:
        return []
    hubs = dict(options.other_hubs)
    own = _size(NAME)
    larger = [
        f"{label} ({size:g}B)"
        for label, _ in others
        if (size := _size(label)) is not None and own is not None and size > own
    ]
    lines: list[list[str]] = []
    for label, predictions in others:
        found = {d.language: d for d in compare(predictions, tuned)}
        theirs, ours = shared(predictions, tuned)
        name = (
            f"[{label}](https://huggingface.co/{hubs[label]})"
            if label in hubs
            else label
        )
        lines += [
            [
                name,
                language_name(x),
                str(d.questions),
                _score(d.first_accuracy, d.questions),
                _score(d.second_accuracy, d.questions),
                *_change(d.first_accuracy, d.second_accuracy, d.interval),
                _seconds(theirs, x),
                _seconds(ours, x),
            ]
            for x in ordered
            if (d := found.get(x))
        ]
    return [
        "### Compared with other models",
        "",
        (
            "The questions are the same seeded sample of question indices in every"
            " language, picked as the --limit option of pilot-kaggle picks them. We ran"
            f" each model ourselves in the same harness, {_prompts(options)}"
            f" Each row is scored on the questions the other model shares with"
            f" {NAME} in that language. Changes are {NAME} minus the other model."
            " Seconds per question are medians of the batched runs."
        ),
        *(
            [f"{join_names(larger)} {_are(larger)} larger than {NAME} ({own:g}B)."]
            if larger and own is not None
            else []
        ),
        "",
        *_table(
            [
                "Model",
                "Language",
                "Questions",
                "Other model",
                NAME,
                "Change (points)",
                "95% interval",
                "Other model seconds per question",
                f"{NAME} seconds per question",
            ],
            lines,
        ),
        "",
    ]


BIRD_NOTE = (
    "BIRD has larger, messier real-world style databases than Spider. SQLinguist-4B was"
    " never trained on BIRD. OmniSQL was trained on BIRD train. Each model got the"
    " question evidence as the hint, and a prediction is correct when it returns the"
    " same set of rows as the gold query."
)
BIRD_TRAINED_NOTE = (
    "BIRD has larger, messier real-world style databases than Spider. SQLinguist-4B was"
    " trained on the filtered BIRD train set (birdsql/bird23-train-filtered), with the"
    " hints kept in English. OmniSQL was trained on BIRD train. Each model got the"
    " question evidence as the hint, and a prediction is correct when it returns the"
    " same set of rows as the gold query."
)


def _bird(options: CardOptions) -> list[str]:
    if not options.bird:
        return []
    bird_only = [
        [p for p in predictions if p["language"] == BIRD]
        for _, predictions in options.bird
    ]
    if len({frozenset(p["id"] for p in rows) for rows in bird_only}) > 1:
        msg = "BIRD files answered different questions"
        raise ValueError(msg)
    overlap = set(options.bird_overlap)
    if overlap:
        if missing := sorted(overlap - set(options.bird_db_ids)):
            msg = f"overlap databases not in the BIRD dev file: {', '.join(missing)}"
            raise ValueError(msg)
        last = max(p["id"] for p in bird_only[0])
        if last >= len(options.bird_db_ids):
            msg = (
                f"BIRD dev file has {len(options.bird_db_ids)} questions but the"
                f" predictions reach id {last}"
            )
            raise ValueError(msg)
    kept = {i for i, db in enumerate(options.bird_db_ids) if db not in overlap}
    lines = [
        [
            label,
            str(len(rows)),
            _score(accuracy, len(rows)),
            *([_score(*_without(rows, kept))] if overlap else []),
            f"[{percent(low)}, {percent(high)}]",
            _seconds(rows, BIRD),
        ]
        for label, predictions in options.bird
        for rows in [[p for p in predictions if p["language"] == BIRD]]
        for accuracy in [sum(p["correct"] for p in rows) / len(rows)]
        for low, high in [accuracy_interval([p["correct"] for p in rows])]
    ]
    ids = sorted(p["id"] for p in bird_only[0])
    dropped = len(ids) - sum(i in kept for i in ids)
    return [
        "### BIRD dev (English)",
        "",
        BIRD_TRAINED_NOTE if options.bird_trained else BIRD_NOTE,
        *(["", options.bird_note] if options.bird_note else []),
        *(
            [
                "",
                (
                    "Accuracy without overlap leaves out the dev databases"
                    f" {', '.join(sorted(overlap))}"
                    f" ({dropped:,} of {len(ids):,} questions),"
                    " which the training data of a model touched."
                ),
            ]
            if overlap
            else []
        ),
        "",
        *_table(
            [
                "Model",
                "Questions",
                "Accuracy",
                *(["Accuracy without overlap"] if overlap else []),
                "95% interval",
                "Seconds per question",
            ],
            lines,
        ),
        "",
    ]


def _without(rows: list[Prediction], kept: set[int]) -> tuple[float, int]:
    left = [p["correct"] for p in rows if p["id"] in kept]
    return sum(left) / len(left), len(left)


def ablation_reading(
    label: str,
    found: dict[str, Difference],
    ordered: list[str],
    overall: Difference | None,
) -> str:
    above = [x for x in ordered if x in found and found[x].interval[0] > 0]
    below = [x for x in ordered if x in found and found[x].interval[1] < 0]
    within = [x for x in ordered if x in found and x not in above and x not in below]
    sentences: list[str] = []
    for names, side, word in ((above, "above", "ahead of"), (below, "below", "behind")):
        if names:
            plural = "intervals" if len(names) > 1 else "an interval"
            where = join_names([language_name(x) for x in names])
            sentences.append(
                f"{NAME} is {word} {label} in {where}, with {plural} {side} zero."
            )
    if within:
        sentences.append(_within_noise(within))
    if overall:
        low, high = (_bound(x) for x in overall.interval)
        change = _bound(overall.difference)
        if overall.interval[0] > 0:
            direction = f"{NAME} is ahead of {label} overall."
        elif overall.interval[1] < 0:
            direction = f"{NAME} is behind {label} overall."
        else:
            direction = (
                "The change overall is within noise, since the interval includes zero."
            )
        lead = (
            f"Across all human-checked languages pooled, the change is {change} points,"
            f" with a 95% interval of [{low}, {high}]."
        )
        sentences.append(f"{lead} {direction}")
    return " ".join(sentences)


def _ablations(
    options: CardOptions, tuned: list[Prediction], ordered: list[str]
) -> list[str]:
    notes = dict(options.ablation_notes)
    if unnoted := [x for x, _ in options.ablations if x not in notes]:
        msg = f"ablation needs a note: {', '.join(unnoted)}"
        raise ValueError(msg)
    machine_made = options.machine_made
    body: list[str] = []
    keys = {(p["language"], p["id"]) for p in tuned}
    for label, predictions in options.ablations:
        if {(p["language"], p["id"]) for p in predictions} != keys:
            msg = f"ablation {label} must answer exactly the tuned questions"
            raise ValueError(msg)
        found = {d.language: d for d in compare(predictions, tuned)}
        theirs, ours = shared(predictions, tuned)
        human = [p for p in theirs if p["language"] not in machine_made]
        overall = (
            pooled(human, [p for p in ours if p["language"] not in machine_made])
            if human
            else None
        )

        def table(
            names: list[str], label: str = label, found: dict[str, Difference] = found
        ) -> list[str]:
            return _table(
                [
                    "Language",
                    "Questions",
                    label,
                    NAME,
                    "Change (points)",
                    "95% interval",
                ],
                [
                    [
                        language_name(x),
                        str(d.questions),
                        _score(d.first_accuracy, d.questions),
                        _score(d.second_accuracy, d.questions),
                        *_change(d.first_accuracy, d.second_accuracy, d.interval),
                    ]
                    for x in names
                    if (d := found.get(x))
                ],
            )

        machine = [x for x in ordered if x in machine_made and x in found]
        heading = "Previous release" if label in options.previous else "Ablation"
        body += [
            f"### {heading}: {label}",
            "",
            notes[label],
            "",
            ablation_reading(label, found, ordered, overall),
            f"Changes are {NAME} minus {label}, on the same full dev sets.",
            "",
            *table([x for x in ordered if x not in machine_made]),
            "",
            *(
                [
                    "#### Machine-translated test sets",
                    "",
                    (
                        "These questions were translated by machine and not checked"
                        " by people."
                    ),
                    "",
                    *table(machine),
                    "",
                ]
                if machine
                else []
            ),
        ]
    return body


def _hardness(
    levels: list[HardnessRow],
    pooled: list[HardnessRow],
    machine_made: tuple[str, ...],
) -> list[str]:
    header = [
        "Language",
        "Hardness",
        "Questions",
        BASE,
        NAME,
        "Change (points)",
        "95% interval",
    ]

    def rows(found: list[HardnessRow], name: str | None = None) -> list[list[str]]:
        return [
            [
                name or language_name(r.language),
                r.hardness,
                str(r.questions),
                _score(r.first_accuracy, r.questions),
                _score(r.second_accuracy, r.questions),
                *_change(r.first_accuracy, r.second_accuracy, r.interval),
            ]
            for r in found
        ]

    human = [r for r in levels if r.language not in machine_made]
    machine = [r for r in levels if r.language in machine_made]
    above = [f"{r.language} {r.hardness}" for r in levels if r.interval[0] > 0]
    caption = (
        f"Only {join_names(above)} {'sits' if len(above) == 1 else 'sit'} above zero."
        if above
        else "No bar sits above zero."
    )
    body = [
        "### Results by hardness",
        "",
        "Spider hardness levels, from the parsed gold SQL.",
        "",
        "<details>",
        "<summary>Per language and level</summary>",
        "",
        *_table(header, [*rows(pooled, "All human-checked languages"), *rows(human)]),
        "",
    ]
    if machine:
        body += [
            "#### Machine-translated test sets",
            "",
            *_table(header, rows(machine)),
        ]
        body.append("")
    return [
        *body,
        "</details>",
        "",
        "![Change by hardness level](hardness.png)",
        "",
        f"Whiskers: paired 95% interval of the change. {caption}",
        "",
    ]


@dataclass(frozen=True)
class CardOptions:
    machine_made: tuple[str, ...]
    hf_dataset: str
    licence: str
    model_id: str
    disjoint: str
    adapter: bool = False
    single_turn: bool = False
    base_single_turn: bool = False
    training_data: str = ""
    data_licence: str = ""
    others: tuple[tuple[str, list[Prediction]], ...] = field(default_factory=tuple)
    code_url: str = ""
    demo_url: str = ""
    notebook_url: str = ""
    adapter_subfolder: str = ""
    other_hubs: tuple[tuple[str, str], ...] = field(default_factory=tuple)
    format_check: list[Prediction] = field(default_factory=list[Prediction])
    extra_citations: str = ""
    ablations: tuple[tuple[str, list[Prediction]], ...] = field(default_factory=tuple)
    ablation_notes: tuple[tuple[str, str], ...] = field(default_factory=tuple)
    bird: tuple[tuple[str, list[Prediction]], ...] = field(default_factory=tuple)
    bird_overlap: tuple[str, ...] = ()
    bird_db_ids: tuple[str, ...] = ()
    bird_trained: bool = False
    prompt_version: str = DEFAULT_PROMPT_VERSION
    hardware: str = ""
    other_prompt_version: str = ""
    previous: tuple[str, ...] = ()
    bird_note: str = ""


def _format_check(
    other_format: list[Prediction], base: list[Prediction], *, base_single_turn: bool
) -> str:
    found = compare(other_format, base)
    if not found:
        return ""
    largest = max(abs(100 * d.difference) for d in found)
    moved = sum(d.interval[0] > 0 or d.interval[1] < 0 for d in found)
    where = "in its own turn" if base_single_turn else "inside the user turn"
    count = (
        "none" if not moved else f"{moved} {'language' if moved == 1 else 'languages'}"
    )
    return (
        f"Scored with the system text {where} instead, the base model moves by at"
        f" most {largest:.1f} points in any language, and in {count} significantly."
    )


def _model_entry(model_id: str) -> str:
    owner = model_id.partition("/")[0]
    return "\n".join([
        f"@misc{{{model_id.replace('/', '-')},",
        f"    title = {{{NAME}: multilingual text-to-SQL, tuned from {BASE}}},",
        f"    author = {{{owner}}},",
        "    howpublished = {Hugging Face model},",
        f"    url = {{https://huggingface.co/{model_id}}}",
        "}",
    ])


def build_card(
    base: list[Prediction],
    tuned: list[Prediction],
    labels: list[str],
    training: dict[str, Any],
    options: CardOptions,
) -> str:
    """Return the card text."""
    machine_made, adapter = options.machine_made, options.adapter
    full_tuned = tuned
    trimmed = len(shared(base, tuned)[0]) != len(base) or len(
        shared(base, tuned)[1]
    ) != len(tuned)
    base, tuned = shared(base, tuned)
    languages = _languages(tuned)
    _same_questions(tuned, languages)
    _known_sources(languages, machine_made)
    differences = {d.language: d for d in compare(base, tuned)}
    ordered = order(languages, machine_made)
    human_base = [p for p in base if p["language"] not in machine_made]
    human_tuned = [p for p in tuned if p["language"] not in machine_made]
    notes = Notes(
        pooled(human_base, human_tuned) if human_base else None,
        trimmed,
        _format_check(
            options.format_check, base, base_single_turn=options.base_single_turn
        )
        if options.format_check
        else "",
    )
    kind = (
        f"A LoRA adapter for {MODEL_ID} that writes"
        if adapter
        else f"{MODEL_ID} fine-tuned to write"
    )
    body = [
        f"# {NAME}: multilingual text-to-SQL, tuned from {MODEL_ID}",
        "",
        *_links(options),
        (
            f"{kind} SQLite queries from a database schema and a question in"
            f" {len(languages)} languages."
        ),
        "",
        *_results(differences, ordered, options, notes),
        *_versus(options, full_tuned, ordered),
        *_others(options, full_tuned, ordered),
        *_ablations(options, full_tuned, ordered),
        *_bird(options),
        *_hardness(
            by_hardness(base, tuned, labels),
            by_hardness(human_base, human_tuned, labels, pooled=True),
            machine_made,
        ),
        *provenance(languages, machine_made),
        *(
            ["## Training data", "", options.training_data, ""]
            if options.training_data
            else []
        ),
        *_training(training),
        *_usage(options, training),
        "## Intended use",
        "",
        INTENDED_USE,
        "",
        *_limitations(
            languages, machine_made, options.disjoint, bird=bool(options.bird)
        ),
        *_reproduce(languages, options),
        *_licence(options),
        "## Citation",
        "",
        "```bibtex",
        "\n\n".join([
            BIBTEX,
            _model_entry(options.model_id),
            *filter(None, [options.extra_citations]),
        ]),
        "```",
        "",
    ]
    front = _front_matter(
        languages, {x: differences[x].second_accuracy for x in languages}, options
    )
    return "\n".join([*front, _script_once("\n".join(body), languages)])


def _other(value: str) -> tuple[str, Path]:
    label, _, path = value.partition("=")
    if not label or not path:
        msg = f"expected LABEL=PATH, got {value!r}"
        raise argparse.ArgumentTypeError(msg)
    return label, Path(path)


def _note(value: str) -> tuple[str, str]:
    label, _, text = value.partition("=")
    if not label or not text:
        msg = f"expected LABEL=TEXT, got {value!r}"
        raise argparse.ArgumentTypeError(msg)
    return label, text


def _hub(value: str) -> tuple[str, str]:
    label, _, found = value.partition("=")
    if not label or not found:
        msg = f"expected LABEL=HUB_ID, got {value!r}"
        raise argparse.ArgumentTypeError(msg)
    return label, hub_id(found)


def main(argv: list[str] | None = None) -> None:  # ruff: ignore[too-many-statements] - one statement per command line option
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("base", type=Path)
    _ = parser.add_argument("tuned", type=Path)
    _ = parser.add_argument("--dev-json", type=Path, required=True)
    _ = parser.add_argument("--training", type=Path, required=True)
    _ = parser.add_argument("--hf-dataset", required=True)
    _ = parser.add_argument("--license", required=True)
    _ = parser.add_argument("--model-id", required=True)
    _ = parser.add_argument("--out", type=Path, required=True)
    _ = parser.add_argument(
        "--machine-made",
        type=lambda x: tuple(x.split(",")),
        default=("it", "hi"),
        help="comma-separated languages whose questions were machine translated",
    )
    _ = parser.add_argument("--adapter", action="store_true")
    _ = parser.add_argument(
        "--single-turn",
        action="store_true",
        help="the scored runs put the system text in the user turn",
    )
    _ = parser.add_argument(
        "--base-single-turn",
        action="store_true",
        help="the base run put the system text in the user turn",
    )
    _ = parser.add_argument(
        "--other",
        type=_other,
        action="append",
        default=[],
        metavar="LABEL=PATH",
        help="predictions of another model, added to a comparison table (repeatable)",
    )
    _ = parser.add_argument(
        "--other-hub",
        type=_hub,
        action="append",
        default=[],
        metavar="LABEL=HUB_ID",
        help="the Hub model behind an --other label (repeatable)",
    )
    _ = parser.add_argument(
        "--ablation",
        type=_other,
        action="append",
        default=[],
        metavar="LABEL=PATH",
        help="predictions of an ablation model on the same full dev sets (repeatable)",
    )
    _ = parser.add_argument(
        "--ablation-note",
        type=_note,
        action="append",
        default=[],
        metavar="LABEL=TEXT",
        help="how the ablation differs, one note for each --ablation label",
    )
    _ = parser.add_argument(
        "--bird",
        type=_other,
        action="append",
        default=[],
        metavar="LABEL=PATH",
        help="predictions of a model on BIRD dev (repeatable)",
    )
    _ = parser.add_argument(
        "--bird-overlap",
        action="append",
        default=[],
        metavar="DB_ID",
        help="a BIRD dev database the training data touched (repeatable)",
    )
    _ = parser.add_argument(
        "--bird-dev",
        type=Path,
        help="BIRD dev.json, in the order of the prediction ids",
    )
    _ = parser.add_argument(
        "--bird-trained",
        action="store_true",
        help="say the tuned model was trained on the filtered BIRD train set",
    )
    _ = parser.add_argument(
        "--prompt-version",
        choices=sorted(SYSTEM_PROMPTS),
        default=DEFAULT_PROMPT_VERSION,
        help="the prompt version the models were scored and trained with",
    )
    _ = parser.add_argument(
        "--hardware",
        default="",
        help="where the runs were decoded, in place of 'on a Kaggle T4'",
    )
    _ = parser.add_argument(
        "--other-prompt-version",
        choices=sorted(SYSTEM_PROMPTS),
        default="",
        help="the prompt version the --other models were scored with",
    )
    _ = parser.add_argument(
        "--previous",
        action="append",
        default=[],
        metavar="LABEL",
        help="an --ablation label that is the previous release (repeatable)",
    )
    _ = parser.add_argument(
        "--bird-note", default="", help="a paragraph added to the BIRD section"
    )
    _ = parser.add_argument(
        "--format-check",
        type=Path,
        help="the base predictions scored in the other prompt format",
    )
    _ = parser.add_argument(
        "--extra-citations", type=Path, help="a BibTeX file added to the citations"
    )
    _ = parser.add_argument("--code-url", default="")
    _ = parser.add_argument("--demo-url", default="")
    _ = parser.add_argument("--notebook-url", default="")
    _ = parser.add_argument(
        "--adapter-subfolder",
        default="",
        help="folder of the LoRA adapter inside the model repo",
    )
    _ = parser.add_argument(
        "--dataset-card",
        type=Path,
        help="the dataset README whose front matter names the data licence",
    )
    args = parser.parse_args(argv)
    if args.bird_overlap and not (args.bird and args.bird_dev):
        parser.error("--bird-overlap needs --bird and --bird-dev")
    if unknown := [x for x, _ in args.other_hub if x not in {y for y, _ in args.other}]:
        parser.error(f"--other-hub has no matching --other: {', '.join(unknown)}")
    for flag, pairs in (
        ("--ablation", args.ablation),
        ("--ablation-note", args.ablation_note),
    ):
        labels = [x for x, _ in pairs]
        if repeated := sorted({x for x in labels if labels.count(x) > 1}):
            parser.error(f"{flag} given twice for: {', '.join(repeated)}")
    named = {x for x, _ in args.ablation}
    if unknown := sorted(set(args.previous) - named):
        parser.error(f"--previous has no matching --ablation: {', '.join(unknown)}")
    if unknown := [x for x, _ in args.ablation_note if x not in named]:
        parser.error(
            f"--ablation-note has no matching --ablation: {', '.join(unknown)}"
        )
    if missing := sorted(named - {x for x, _ in args.ablation_note}):
        parser.error(f"--ablation needs an --ablation-note: {', '.join(missing)}")
    training = json.loads(args.training.read_text(encoding="utf-8"))
    rows = _train_rows(training, args.training.parent)
    base, tuned, labels = (
        load(args.base),
        load(args.tuned),
        load_hardness(args.dev_json),
    )
    card = build_card(
        base,
        tuned,
        labels,
        training,
        CardOptions(
            args.machine_made,
            args.hf_dataset,
            args.license,
            args.model_id,
            _disjoint(
                args.dev_json,
                rows,
                frozenset(x["db_id"] for x in read_dev(args.bird_dev))
                if args.bird_dev
                else frozenset(),
            ),
            adapter=args.adapter,
            single_turn=args.single_turn,
            base_single_turn=args.base_single_turn,
            prompt_version=args.prompt_version,
            hardware=args.hardware,
            other_prompt_version=args.other_prompt_version,
            previous=tuple(args.previous),
            bird_note=args.bird_note,
            training_data=_training_data(
                rows, training, args.hf_dataset, bird_trained=args.bird_trained
            ),
            data_licence=_data_licence(args.dataset_card) if args.dataset_card else "",
            others=tuple((label, load(path)) for label, path in args.other),
            code_url=args.code_url,
            demo_url=args.demo_url,
            notebook_url=args.notebook_url,
            adapter_subfolder=args.adapter_subfolder,
            other_hubs=tuple(args.other_hub),
            ablations=tuple((label, load(path)) for label, path in args.ablation),
            ablation_notes=tuple(args.ablation_note),
            bird=tuple((label, load(path)) for label, path in args.bird),
            bird_overlap=tuple(args.bird_overlap),
            bird_db_ids=(
                tuple(x["db_id"] for x in read_dev(args.bird_dev))
                if args.bird_dev
                else ()
            ),
            bird_trained=args.bird_trained,
            format_check=load(args.format_check) if args.format_check else [],
            extra_citations=(
                args.extra_citations.read_text(encoding="utf-8").strip()
                if args.extra_citations
                else ""
            ),
        ),
    )
    from sqlpilot.charts import write_charts  # ruff: ignore[import-outside-top-level] - matplotlib is an optional group

    write_charts(base, tuned, labels, args.machine_made, args.out)
    _ = (args.out / "README.md").write_text(card, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
