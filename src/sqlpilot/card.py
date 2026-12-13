"""Write the Hugging Face model card for the tuned model, with its two charts.

Usage: sqlpilot-card BASE_JSONL TUNED_JSONL --dev-json DEV_EN --training TRAINING_JSON
       --hf-dataset ID --license ID --model-id ID --out DIR [--machine-made it,hi]
       [--adapter] [--single-turn] [--base-single-turn] [--other LABEL=PATH]
       [--code-url URL] [--demo-url URL] [--notebook-url URL]
       [--adapter-subfolder NAME] [--dataset-card README]
TRAINING_JSON is a dict. The keys method, rank, alpha, epochs, learning_rate, steps,
batch_size, max_length, target_modules, rows, hardware, platform and selection are
printed when present. The optional keys source and requirements add a sentence to the
training data paragraph and the usage section. The key train_file is required: it
names a JSONL file of training rows with a db_id each (and a language where known),
relative to TRAINING_JSON's folder, checked against the dev databases. The card is
refused when the rows are empty or share a database with dev.
--other LABEL=PATH adds a predictions file of another model to a comparison table.
--dataset-card names the dataset README whose front matter gives the data licence.
"""

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from sqlpilot.pilot import MODEL_ID, SYSTEM_PROMPT, build_prompt
from sqlpilot.release import DEV_NAMES
from sqlpilot.spiderdata import db_ids_of
from sqlpilot.summary import (
    BASELINE,
    Difference,
    HardnessRow,
    Prediction,
    by_hardness,
    compare,
    load,
    load_hardness,
    order,
    percent,
    shared,
    signed,
)

TRAINING_KEYS = (
    ("method", "Method"),
    ("rank", "LoRA rank"),
    ("alpha", "LoRA alpha"),
    ("target_modules", "LoRA target modules"),
    ("epochs", "Epochs"),
    ("steps", "Steps"),
    ("batch_size", "Batch size"),
    ("max_length", "Maximum sequence length"),
    ("learning_rate", "Learning rate"),
    ("rows", "Training rows"),
    ("hardware", "Hardware"),
    ("platform", "Platform"),
    ("selection", "Iteration chosen by"),
)
SCORING = (
    "Scores are execution accuracy (EX) on the original Spider database, following"
    " the execution check of Spider's test-suite-sql-eval. They are not test-suite"
    " accuracy. The answer is the last fenced SQL block, cut at its first statement."
    " Decoding is batched FP16 greedy with thinking off, on a Kaggle T4. Changes are"
    " tuned minus base, with a paired bootstrap 95% interval over the questions both"
    " models answered."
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
MACHINE_NOTE = "{verb} our own machine translation{plural} of Spider dev."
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
WEIGHT_LICENCES = {"apache-2.0": "Apache-2.0, the licence of Qwen3.5-4B"}
MULTISPIDER = "dreamerdeo/multispider"
PORTUGUESE = "Marchanjo/spider-pt"
MULTISPIDER_LANGUAGES = ("en", "de", "es", "fr", "ja", "zh", "vi")
DATASET_ID = re.compile(r"[A-Za-z0-9][\w.-]*(/[\w.-]+)?")
LICENSE_ID = re.compile(r"[A-Za-z0-9][\w.-]*")
SIZE = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)[bB]\b")


def _name(language: str) -> str:
    name = DEV_NAMES.get(language, language)
    base, _, script = name.removesuffix(")").partition(" (")
    return f"{base} ({language}, {script})" if script else f"{base} ({language})"


def _quoted(value: str) -> str:
    return json.dumps(value)


def _join(names: list[str]) -> str:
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
            languages=_join([_name(x) for x in multi]),
            verb="comes" if len(multi) == 1 else "come",
        )
        if multi
        else "",
        PORTUGUESE_NOTE if "pt" in languages else "",
        f"{_join([_name(x) for x in machine])} "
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
        f'SYSTEM_PROMPT = """{SYSTEM_PROMPT}"""',
        f"USER_TEMPLATE = {template!r}",
        "",
        "",
        "def schema_of(db_path):",
        "    db = sqlite3.connect(db_path)",
        '    rows = db.execute("SELECT sql FROM sqlite_master"',
        "                      \" WHERE type = 'table' AND sql IS NOT NULL\")",
        '    return "\\n\\n".join(sql for (sql,) in rows).replace("\\r\\n", "\\n")',
        "",
        "",
        f'tokenizer = AutoTokenizer.from_pretrained("{tokenizer_id}")',
        *load_lines,
        "",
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
        SCHEMA_NOTE,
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


def _disjoint(dev_json: Path, rows: list[dict[str, Any]]) -> str:
    """Return the no-shared-database sentence, or raise on a shared database."""
    train = {row["db_id"] for row in rows}
    dev = db_ids_of(dev_json)
    if train & dev:
        shared_ids = ", ".join(sorted(train & dev))
        msg = f"train and dev sets share databases: {shared_ids}"
        raise ValueError(msg)
    return (
        f"None of the {len(dev)} dev databases appears in the training rows"
        f" ({len(train)} training databases, checked when this card was written)."
    )


def _training_data(
    rows: list[dict[str, Any]], training: dict[str, Any], hf_dataset: str
) -> str:
    counts = Counter(row["language"] for row in rows if "language" in row)
    per_language = ", ".join(
        f"{x} {counts[x]:,}"
        for x in sorted(counts, key=lambda language: (language != BASELINE, language))
    )
    source = str(training.get("source", "")).rstrip(".")
    parts = [
        (
            f"The model was trained on {len(rows):,} rows from"
            f" {len({row['db_id'] for row in rows})} Spider train databases."
        ),
        f"Rows per language: {per_language}." if per_language else "",
        f"Source: {source}." if source else "",
        f"Data: [{hf_dataset}](https://huggingface.co/datasets/{hf_dataset}).",
        "Training and test sets both come from Spider, so the gains are in-domain.",
    ]
    return " ".join(x for x in parts if x)


def _limitations(
    languages: list[str], machine_made: tuple[str, ...], disjoint: str
) -> list[str]:
    machine = [x for x in languages if x in machine_made]
    lines = ["## Limitations and contamination", "", disjoint, ""]
    if machine:
        lines += [
            (
                f"The test sets for {_join([_name(x) for x in machine])} are"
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
        (
            "The model was measured on Spider only, with SQLite databases only."
            " Other schemas, other SQL dialects and other benchmarks are untested."
        ),
        "",
        (
            "Spider dev has been public since 2018 and may be in the base model's"
            " pretraining. That affects base and tuned alike."
        ),
        "",
    ]


USER = "YOUR_KAGGLE_USER"


def _reproduce(languages: list[str], options: CardOptions) -> list[str]:
    model = "/kaggle/input/tuned"
    if options.adapter_subfolder:
        model += f"/{options.adapter_subfolder}"
    tuned_name = model.rsplit("/", 1)[1]
    extras = [
        f"--extra {x}=/kaggle/input/ours/dev_{x}.jsonl"
        for x in languages
        if x in options.machine_made
    ]
    datasets = [
        f"--dataset {USER}/tuned",
        *([f"--dataset {USER}/ours"] if extras else []),
    ]
    base = f"uv run pilot-kaggle push --user {USER} --slug sqlpilot-base"
    tuned = " ".join([
        f"uv run pilot-kaggle push --user {USER} --slug sqlpilot-tuned",
        *datasets,
        f"--model {model}",
        *(["--single-turn"] if options.single_turn else []),
        *extras,
    ])
    intro = " ".join([
        "From a checkout of the code repository.",
        f"`{USER}/tuned` is a Kaggle dataset holding this model's files.",
        *([f"`{USER}/ours` holds the machine-made dev files."] if extras else []),
        "`dev_en.json` is MultiSpider's English dev file.",
    ])
    return [
        "## Reproduce",
        "",
        intro,
        "",
        "```",
        base,
        tuned,
        f"uv run pilot-kaggle pull --user {USER} --slug sqlpilot-base --out out",
        f"uv run pilot-kaggle pull --user {USER} --slug sqlpilot-tuned --out out",
        (
            "uv run pilot-summary --compare out/predictions-base.jsonl"
            f" out/predictions-{tuned_name}.jsonl --by-hardness dev_en.json"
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
                    f"Training data: {options.data_licence}, as stated on the card"
                    f" of {options.hf_dataset}."
                )
            ]
            if options.data_licence
            else []
        ),
        "",
    ]


def _size(label: str) -> float | None:
    found = SIZE.search(label)
    return float(found[1]) if found else None


def _reading(differences: dict[str, Difference], languages: list[str]) -> list[str]:
    """Say which changes have an interval above zero, below zero or across it."""
    above = [x for x in languages if differences[x].interval[0] > 0]
    below = [x for x in languages if differences[x].interval[1] < 0]
    within = [x for x in languages if x not in above and x not in below]
    sentences: list[str] = []
    for found, verb, side in ((above, "gains", "above"), (below, "loses", "below")):
        if found:
            points = sorted(abs(100 * differences[x].difference) for x in found)
            low, high = f"{points[0]:.1f}", f"{points[-1]:.1f}"
            span = low if low == high else f"{low} to {high}"
            names = _join([_name(x) for x in found])
            plural = "intervals" if len(found) > 1 else "an interval"
            sentences.append(
                f"Tuning {verb} {span} points in {names}, with {plural} {side} zero."
            )
    if within:
        names = _join([_name(x) for x in within])
        noun = "changes" if len(within) > 1 else "change"
        cause = (
            "their intervals include" if len(within) > 1 else "its interval includes"
        )
        sentences.append(
            f"The {noun} in {names} {_are(within)} within noise, since {cause} zero."
        )
    return [" ".join(sentences), ""]


def _results(
    differences: dict[str, Difference],
    ordered: list[str],
    options: CardOptions,
) -> list[str]:
    machine_made = options.machine_made
    header = [
        "Language",
        "Questions",
        "Base",
        "Tuned",
        "Change (points)",
        "95% interval",
        "Only base right",
        "Only tuned right",
    ]

    def rows(wanted: list[str]) -> list[list[str]]:
        return [
            [
                _name(x),
                str(d.questions),
                _score(d.first_accuracy, d.questions),
                _score(d.second_accuracy, d.questions),
                *_change(d.first_accuracy, d.second_accuracy, d.interval),
                str(d.test.only_first),
                str(d.test.only_second),
            ]
            for x in wanted
            if (d := differences[x])
        ]

    human = [x for x in ordered if x not in machine_made]
    machine = [x for x in ordered if x in machine_made]
    body = [
        "## Results",
        "",
        *_reading(differences, ordered),
        _scoring(options.code_url),
        "Each score is followed by the number of questions answered correctly.",
        *([PROMPT_DIFFERS] if options.base_single_turn != options.single_turn else []),
        "",
        *_table(header, rows(human)),
        "",
    ]
    if machine:
        body += [
            "### Machine-translated test sets",
            "",
            "These questions were translated by machine and not checked by people.",
            "",
            *_table(header, rows(machine)),
            "",
        ]
    return [
        *body,
        "![Execution accuracy per language](accuracy.png)",
        "",
        "Whiskers: 95% bootstrap interval of each model's accuracy.",
        "",
    ]


def _scoring(code_url: str) -> str:
    if not code_url:
        return SCORING
    return f"{SCORING} The scorer is [execacc.py]({code_url.rstrip('/')}{SCORER_PATH})."


def _others(
    others: tuple[tuple[str, list[Prediction]], ...],
    tuned: list[Prediction],
    ordered: list[str],
) -> list[str]:
    if not others:
        return []
    own = _size(NAME)
    larger = [
        f"{label} ({size:g}B)"
        for label, _ in others
        if (size := _size(label)) is not None and own is not None and size > own
    ]
    lines: list[list[str]] = []
    for label, predictions in others:
        found = {d.language: d for d in compare(predictions, tuned)}
        lines += [
            [
                label,
                _name(x),
                str(d.questions),
                _score(d.first_accuracy, d.questions),
                _score(d.second_accuracy, d.questions),
                *_change(d.first_accuracy, d.second_accuracy, d.interval),
            ]
            for x in ordered
            if (d := found.get(x))
        ]
    return [
        "### Compared with other models",
        "",
        (
            f"Each row is scored on the questions the other model shares with {NAME}"
            " in that language. Changes are tuned minus the other model."
        ),
        *(
            [f"{_join(larger)} {_are(larger)} larger than {NAME} ({own:g}B)."]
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
                "Tuned",
                "Change (points)",
                "95% interval",
            ],
            lines,
        ),
        "",
    ]


def _hardness(
    levels: list[HardnessRow],
    pooled: list[HardnessRow],
    machine_made: tuple[str, ...],
) -> list[str]:
    header = [
        "Language",
        "Hardness",
        "Questions",
        "Base",
        "Tuned",
        "Change (points)",
        "95% interval",
    ]

    def rows(found: list[HardnessRow], name: str | None = None) -> list[list[str]]:
        return [
            [
                name or _name(r.language),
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
        f"Only {_join(above)} {'sits' if len(above) == 1 else 'sit'} above zero."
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
    base, tuned = shared(base, tuned)
    languages = _languages(tuned)
    _same_questions(tuned, languages)
    _known_sources(languages, machine_made)
    differences = {d.language: d for d in compare(base, tuned)}
    ordered = order(languages, machine_made)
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
        *_results(differences, ordered, options),
        *_others(options.others, full_tuned, ordered),
        *_hardness(
            by_hardness(base, tuned, labels),
            by_hardness(
                [p for p in base if p["language"] not in machine_made],
                [p for p in tuned if p["language"] not in machine_made],
                labels,
                pooled=True,
            ),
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
        *_limitations(languages, machine_made, options.disjoint),
        *_reproduce(languages, options),
        *_licence(options),
        "## Citation",
        "",
        "```bibtex",
        BIBTEX,
        "```",
        "",
    ]
    front = _front_matter(
        languages, {x: differences[x].second_accuracy for x in languages}, options
    )
    return "\n".join([*front, *body])


def _other(value: str) -> tuple[str, Path]:
    label, _, path = value.partition("=")
    if not label or not path:
        msg = f"expected LABEL=PATH, got {value!r}"
        raise argparse.ArgumentTypeError(msg)
    return label, Path(path)


def main(argv: list[str] | None = None) -> None:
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
            _disjoint(args.dev_json, rows),
            adapter=args.adapter,
            single_turn=args.single_turn,
            base_single_turn=args.base_single_turn,
            training_data=_training_data(rows, training, args.hf_dataset),
            data_licence=_data_licence(args.dataset_card) if args.dataset_card else "",
            others=tuple((label, load(path)) for label, path in args.other),
            code_url=args.code_url,
            demo_url=args.demo_url,
            notebook_url=args.notebook_url,
            adapter_subfolder=args.adapter_subfolder,
        ),
    )
    from sqlpilot.charts import write_charts  # ruff: ignore[import-outside-top-level] - matplotlib is an optional group

    write_charts(base, tuned, labels, args.machine_made, args.out)
    _ = (args.out / "README.md").write_text(card, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
