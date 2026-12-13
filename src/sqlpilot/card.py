"""Write the Hugging Face model card for the tuned model, with its two charts.

Usage: sqlpilot-card BASE_JSONL TUNED_JSONL --dev-json DEV_EN --training TRAINING_JSON
       --hf-dataset ID --license ID --out DIR [--machine-made it,hi] [--adapter]
       [--single-turn] [--base-single-turn]
TRAINING_JSON is a dict. The keys method, rank, alpha, epochs, learning_rate, rows
and platform are printed when present. The key train_file is required: it names a
JSONL file of training rows with a db_id each, relative to TRAINING_JSON's folder,
checked against the dev databases. The card is refused when the rows are empty or
share a database with dev.
"""

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlpilot.pilot import MODEL_ID, SYSTEM_PROMPT, build_prompt
from sqlpilot.release import DEV_NAMES
from sqlpilot.spiderdata import db_ids_of
from sqlpilot.summary import (
    BASELINE,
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
    ("epochs", "Epochs"),
    ("learning_rate", "Learning rate"),
    ("rows", "Training rows"),
    ("platform", "Platform"),
)
SCORING = (
    "Scores are execution accuracy. Decoding is greedy with thinking off. Each"
    " predicted SQL is executed on the Spider databases and its result is compared"
    " with the result of the gold SQL. Changes are tuned minus base, with a paired"
    " bootstrap 95% interval over the questions both models answered."
)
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
PORTUGUESE_NOTE = (
    "Portuguese (pt) comes from spider-pt (Marchanjo/spider-pt), machine translation"
    " plus manual revision."
)
MACHINE_NOTE = "{verb} our own machine translation of Spider dev."
ENGLISH_NOTE = "English (en) is Spider's original text."
MULTISPIDER_NOTE = (
    "{languages} {verb} from MultiSpider (Dou et al., 2023), the with_English_value"
    " variant: gold SQL, schema and values stay English, and the questions are"
    " human post-edited."
)
YAML_WORDS = frozenset({"null", "yes", "no", "true", "false", "on", "off", "y", "n"})
NAME = "SQLinguist-4B"
MULTISPIDER = "dreamerdeo/multispider"
PORTUGUESE = "Marchanjo/spider-pt"
MULTISPIDER_LANGUAGES = ("en", "de", "es", "fr", "ja", "zh", "vi")
DATASET_ID = re.compile(r"[A-Za-z0-9][\w.-]*(/[\w.-]+)?")
LICENSE_ID = re.compile(r"[A-Za-z0-9][\w.-]*")


def _name(language: str) -> str:
    name = DEV_NAMES.get(language, language)
    base, _, script = name.removesuffix(")").partition(" (")
    return f"{base} ({language}, {script})" if script else f"{base} ({language})"


def _join(names: list[str]) -> str:
    return " and ".join([", ".join(names[:-1]), names[-1]] if len(names) > 1 else names)


def _plain_yaml_text(value: str) -> bool:
    if value.lower() in YAML_WORDS:
        return False
    try:
        _ = float(value)
    except ValueError:
        return True
    return False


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
        + MACHINE_NOTE.format(verb="is" if len(machine) == 1 else "are")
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
            f"      type: {hf_dataset}",
            f"      config: dev_{language}",
        ]
    source = PORTUGUESE if language == "pt" else MULTISPIDER
    return [f"      name: Spider dev {language}", f"      type: {source}"]


def _front_matter(
    languages: list[str],
    accuracy: dict[str, float],
    options: CardOptions,
) -> list[str]:
    hf_dataset, licence = options.hf_dataset, options.licence
    for value, pattern in ((hf_dataset, DATASET_ID), (licence, LICENSE_ID)):
        if not (pattern.fullmatch(value) and _plain_yaml_text(value)):
            msg = f"not a valid front matter id: {value!r}"
            raise ValueError(msg)
    adapter = options.adapter
    lines = [
        "---",
        f"base_model: {MODEL_ID}",
        f"license: {licence}",
        "language:",
        *(f"- {language}" for language in languages),
        "datasets:",
        f"- {hf_dataset}",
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


def _usage(model_id: str, *, adapter: bool, single_turn: bool) -> list[str]:
    template = build_prompt("{schema}", "{question}")
    load_lines = (
        [
            "model = AutoModelForCausalLM.from_pretrained(",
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
        if single_turn
        else [
            'messages = [{"role": "system", "content": SYSTEM_PROMPT},',
            '            {"role": "user", "content": prompt}]',
        ]
    )
    return [
        "## How to use",
        "",
        SINGLE_TURN_NOTE if single_turn else SYSTEM_TURN_NOTE,
        "",
        "````python",
        "import torch",
        *(["from peft import PeftModel"] if adapter else []),
        "from transformers import AutoModelForCausalLM, AutoTokenizer",
        "",
        f'SYSTEM_PROMPT = """{SYSTEM_PROMPT}"""',
        f"USER_TEMPLATE = {template!r}",
        "",
        f'tokenizer = AutoTokenizer.from_pretrained("{tokenizer_id}")',
        *load_lines,
        "",
        'prompt = USER_TEMPLATE.format(schema="CREATE TABLE ...", question="...")',
        *messages,
        "text = tokenizer.apply_chat_template(",
        "    messages, tokenize=False, add_generation_prompt=True,",
        "    enable_thinking=False,",
        ")",
        'inputs = tokenizer(text, return_tensors="pt").to(model.device)',
        "output = model.generate(**inputs, max_new_tokens=2048, do_sample=False)",
        "new = output[0, inputs.input_ids.shape[1] :]",
        "print(tokenizer.decode(new, skip_special_tokens=True))",
        "````",
        "",
        "The model answers with one SQL query inside a sql code block.",
        "",
    ]


def _training(training: dict[str, Any]) -> list[str]:
    items = [(label, training[key]) for key, label in TRAINING_KEYS if key in training]
    if not items:
        return []
    return [
        "## Training",
        "",
        *(f"- {label}: {value}" for label, value in items),
        "",
    ]


def _disjoint(dev_json: Path, training: dict[str, Any], folder: Path) -> str:
    """Return the no-shared-database sentence, or raise when the check cannot pass."""
    if "train_file" not in training:
        msg = "training JSON needs train_file for the contamination check"
        raise ValueError(msg)
    path = folder / training["train_file"]
    train = {
        json.loads(line)["db_id"]
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    dev = db_ids_of(dev_json)
    if not train:
        msg = f"no training rows in {path}"
        raise ValueError(msg)
    if train & dev:
        shared_ids = ", ".join(sorted(train & dev))
        msg = f"train and dev sets share databases: {shared_ids}"
        raise ValueError(msg)
    return (
        f"None of the {len(dev)} dev databases appears in the training rows"
        f" ({len(train)} training databases, checked when this card was written)."
    )


def _limitations(
    languages: list[str], machine_made: tuple[str, ...], disjoint: str
) -> list[str]:
    machine = [x for x in languages if x in machine_made]
    lines = ["## Limitations and contamination", "", disjoint, ""]
    if machine:
        lines += [
            (
                f"The test sets for {', '.join(_name(x) for x in machine)} are"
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


def build_card(
    base: list[Prediction],
    tuned: list[Prediction],
    labels: list[str],
    training: dict[str, Any],
    options: CardOptions,
) -> str:
    """Return the card text."""
    machine_made, adapter = options.machine_made, options.adapter
    base, tuned = shared(base, tuned)
    languages = _languages(tuned)
    _same_questions(tuned, languages)
    _known_sources(languages, machine_made)
    differences = {d.language: d for d in compare(base, tuned)}
    ordered = order(languages, machine_made)
    human = [x for x in ordered if x not in machine_made]
    header = [
        "Language",
        "Questions",
        "Base",
        "Tuned",
        "Change (points)",
        "95% interval",
    ]

    def result_rows(wanted: list[str]) -> list[list[str]]:
        return [
            [
                _name(x),
                str(differences[x].questions),
                percent(differences[x].first_accuracy),
                percent(differences[x].second_accuracy),
                *_change(
                    differences[x].first_accuracy,
                    differences[x].second_accuracy,
                    differences[x].interval,
                ),
            ]
            for x in wanted
        ]

    levels = by_hardness(base, tuned, labels)
    level_header = ["Language", "Hardness", "Questions", *header[2:]]

    def level_rows(wanted: list[str]) -> list[list[str]]:
        return [
            [
                _name(r.language),
                r.hardness,
                str(r.questions),
                percent(r.first_accuracy),
                percent(r.second_accuracy),
                *_change(r.first_accuracy, r.second_accuracy, r.interval),
            ]
            for r in levels
            if r.language in wanted
        ]

    machine = [x for x in ordered if x in machine_made]
    kind = "LoRA adapter" if adapter else "model"
    body = [
        f"# {NAME}: multilingual text-to-SQL, tuned from {MODEL_ID}",
        "",
        (
            f"A {kind} for {MODEL_ID} that writes SQLite queries from a database"
            f" schema and a question in {len(languages)} languages."
        ),
        "",
        "## Results",
        "",
        SCORING,
        *([PROMPT_DIFFERS] if options.base_single_turn != options.single_turn else []),
        "",
        *_table(header, result_rows(human)),
        "",
    ]
    if machine:
        body += [
            "### Machine-translated test sets",
            "",
            "These questions were translated by machine and not checked by people.",
            "",
            *_table(header, result_rows(machine)),
            "",
        ]
    body += [
        "![Execution accuracy per language](accuracy.png)",
        "",
        "### Results by hardness",
        "",
        "Spider hardness levels, from the parsed gold SQL.",
        "",
        *_table(level_header, level_rows(human)),
        "",
    ]
    if machine:
        body += [
            "#### Machine-translated test sets",
            "",
            *_table(level_header, level_rows(machine)),
            "",
        ]
    body += [
        "![Change by hardness level](hardness.png)",
        "",
        *provenance(languages, machine_made),
        *_training(training),
        *_usage(options.model_id, adapter=adapter, single_turn=options.single_turn),
        *_limitations(languages, machine_made, options.disjoint),
    ]
    front = _front_matter(
        languages, {x: differences[x].second_accuracy for x in languages}, options
    )
    return "\n".join([*front, *body])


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
    args = parser.parse_args(argv)
    training = json.loads(args.training.read_text(encoding="utf-8"))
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
            _disjoint(args.dev_json, training, args.training.parent),
            adapter=args.adapter,
            single_turn=args.single_turn,
            base_single_turn=args.base_single_turn,
        ),
    )
    from sqlpilot.charts import write_charts  # ruff: ignore[import-outside-top-level] - matplotlib is an optional group

    write_charts(base, tuned, labels, args.machine_made, args.out)
    _ = (args.out / "README.md").write_text(card, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
