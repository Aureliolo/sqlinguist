"""Write the Hugging Face model card for the tuned model, with its two charts.

Usage: sqlpilot-card BASE_JSONL TUNED_JSONL --dev-json DEV_EN --training TRAINING_JSON
       --hf-dataset ID --license ID --out DIR [--machine-made it,hi] [--adapter]
TRAINING_JSON is a dict. The keys method, rank, alpha, epochs, learning_rate, rows
and platform are printed when present. The key train_file is required: it names a JSONL
file of training rows with a db_id each, checked against the dev databases. The card
is refused when the rows are empty or share a database with dev.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlpilot import charts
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
TEMPLATE_NOTE = (
    "The system text goes inside the user turn, as in the evaluation. The user turn"
    " is the system text, a blank line, then the schema and question."
)


def _name(language: str) -> str:
    return f"{DEV_NAMES.get(language, language)} ({language})"


def _languages(predictions: list[Prediction]) -> list[str]:
    found = list(dict.fromkeys(p["language"] for p in predictions))
    return sorted(found, key=lambda language: language != BASELINE)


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


def _front_matter(
    languages: list[str],
    accuracy: dict[str, float],
    hf_dataset: str,
    licence: str,
    *,
    adapter: bool,
) -> list[str]:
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
        "- name: Multilingual text-to-SQL",
        "  results:",
    ]
    for language in languages:
        lines += [
            "  - task:",
            "      type: text-generation",
            "    dataset:",
            f"      name: Spider dev {language}",
            f"      type: spider-dev-{language}",
            "    metrics:",
            "    - type: accuracy",
            "      name: execution accuracy",
            f"      value: {round(100 * accuracy[language], 1)}",
        ]
    return [*lines, "---", ""]


def _usage(model_id: str, *, adapter: bool) -> list[str]:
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
    tokenizer_id = MODEL_ID
    return [
        "## How to use",
        "",
        TEMPLATE_NOTE,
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
        'messages = [{"role": "user", "content": f"{SYSTEM_PROMPT}\\n\\n{prompt}"}]',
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


def _disjoint(dev_json: Path, training: dict[str, Any]) -> str:
    """Return the no-shared-database sentence, or raise when the check cannot pass."""
    if "train_file" not in training:
        msg = "training JSON needs train_file for the contamination check"
        raise ValueError(msg)
    path = Path(training["train_file"])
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
        ]
    return [
        *lines,
        (
            "The model was measured on Spider only, with SQLite databases only."
            " Other schemas, other SQL dialects and other benchmarks are untested."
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
    languages = [x for x in _languages(tuned) if x in {p["language"] for p in base}]
    differences = {d.language: d for d in compare(base, tuned)}
    languages = [x for x in languages if x in differences]
    ordered = [x for x in languages if x not in machine_made] + [
        x for x in languages if x in machine_made
    ]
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
        "# Multilingual text-to-SQL, tuned from " + MODEL_ID,
        "",
        (
            f"A {kind} for {MODEL_ID} that writes SQLite queries from a database"
            f" schema and a question in {len(languages)} languages."
        ),
        "",
        "## Results",
        "",
        SCORING,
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
        *_training(training),
        *_usage(options.model_id, adapter=adapter),
        *_limitations(languages, machine_made, options.disjoint),
    ]
    front = _front_matter(
        languages,
        {x: differences[x].second_accuracy for x in languages},
        options.hf_dataset,
        options.licence,
        adapter=adapter,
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
    args = parser.parse_args(argv)
    training = json.loads(args.training.read_text(encoding="utf-8"))
    card = build_card(
        load(args.base),
        load(args.tuned),
        load_hardness(args.dev_json),
        training,
        CardOptions(
            args.machine_made,
            args.hf_dataset,
            args.license,
            args.model_id,
            _disjoint(args.dev_json, training),
            adapter=args.adapter,
        ),
    )
    args.out.mkdir(parents=True, exist_ok=True)
    charts.main([
        str(args.base),
        str(args.tuned),
        "--dev-json",
        str(args.dev_json),
        "--out",
        str(args.out),
        "--machine-made",
        ",".join(args.machine_made),
    ])
    _ = (args.out / "README.md").write_text(card, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
