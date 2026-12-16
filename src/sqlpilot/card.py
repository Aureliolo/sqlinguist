"""Write the Hugging Face model card for the tuned model, with its two charts.

Usage: sqlpilot-card BASE_JSONL TUNED_JSONL --dev-json DEV_EN --training TRAINING_JSON
       --hf-dataset ID --license ID --model-id ID --out DIR --dataset-card README
       [--bird LABEL=PATH ...] [--bird-dev DEV_JSON] [--previous JSONL]
       [--code-url URL] [--demo-url URL] [--notebook-url URL]
       [--adapter-subfolder NAME] [--base-gpu TEXT] [--tuned-gpu TEXT]
TRAINING_JSON is a dict with the keys rank, alpha, dropout, epochs, steps,
learning_rate, target_modules, requirements, data_config, source_datasets and
train_file. train_file names a JSONL of training rows with a source, a language and a
db_id each, relative to TRAINING_JSON's folder. The card is refused when a row shares a
database with Spider dev or BIRD dev.
--bird adds a BIRD dev predictions file under a label. The labels Qwen3.5-4B and
SQLinguist-4B are the two models, SQLinguist-4B v1 is the first release and OmniSQL-7B
is our own run of that model. --previous is the first release on Spider dev.
--base-gpu and --tuned-gpu say where each model was decoded.
--dataset-card names the dataset README whose front matter gives the data licence.
"""

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from sqlpilot import birdtable, cardcode
from sqlpilot.charts import write_charts
from sqlpilot.pilot import (
    DEFAULT_PROMPT_VERSION,
    MODEL_ID,
    SYSTEM_PROMPTS,
    VALUE_CHARS,
    VALUES_PER_COLUMN,
    read_dev,
)
from sqlpilot.scores import (
    BASE,
    HUMAN,
    LANGUAGES,
    NAME,
    NAMES,
    OMNISQL,
    Scores,
    collect,
    level_name,
)
from sqlpilot.spiderdata import db_ids_of
from sqlpilot.summary import (
    Difference,
    load,
    load_hardness,
    percent,
    signed,
)

DEFAULT_GPU = "a Kaggle T4"
SOURCE_NAMES = {"spider": "Spider train", "bird": "BIRD train", "synsql": "SynSQL-2.5M"}
LICENCE_NAMES = {"cc-by-sa-4.0": "CC BY-SA 4.0", "apache-2.0": "Apache-2.0"}
WEIGHT_LICENCES = {"apache-2.0": "Apache-2.0, as Qwen3.5-4B"}
ALL_PROJECTIONS = "q, k, v, o, gate, up and down projections"
ALL_PROJECTIONS_TEXT = "all attention and MLP projections"
DATASET_ID = re.compile(r"[A-Za-z0-9][\w.-]*(/[\w.-]+)?")
LICENSE_ID = re.compile(r"[A-Za-z0-9][\w.-]*")
VERSION = re.compile(r"transformers (\d+(?:\.\d+)*)")
HF = "https://huggingface.co"
CITATION = """\
@misc{sqlinguist4b,
  title  = {SQLinguist-4B: multilingual text-to-SQL, tuned from Qwen3.5-4B},
  author = {Aureliolo},
  url    = {https://huggingface.co/Aureliolo/SQLinguist-4B}
}"""
TEST_SOURCES = (
    "Test sets: English is Spider dev. German, French, Spanish, Japanese, Chinese and"
    " Vietnamese come from MultiSpider (human post-edited). Portuguese comes from"
    " spider-pt (machine-translated, then revised by its authors)."
)
LIMITATIONS = (
    "SQLite only. Other dialects are untested.",
    (
        "Tested on Spider and BIRD. Training used other databases from the same two"
        " benchmarks, so these are in-domain gains."
    ),
    (
        "Execution accuracy rewards matching the gold query's habits, such as grouping"
        " by"
        " a name. Some answers marked wrong are reasonable."
    ),
    "Translated training questions were checked by script, not by people.",
)


@dataclass(frozen=True)
class CardOptions:
    hf_dataset: str
    licence: str
    model_id: str
    data_licence: str
    code_url: str = ""
    demo_url: str = ""
    notebook_url: str = ""
    adapter_subfolder: str = ""
    base_gpu: str = DEFAULT_GPU
    tuned_gpu: str = DEFAULT_GPU


def _rate(value: float) -> str:
    mantissa, _, exponent = f"{value:.1e}".partition("e")
    return f"{mantissa.removesuffix('.0')}e{int(exponent)}"


def _interval(found: Difference) -> str:
    low, high = (f"{100 * x:.1f}" for x in found.interval)
    return f"{signed(found.difference)} [{low}, {high}]"


def _table(header: list[str], lines: list[list[str]], right: range) -> list[str]:
    return [
        "| " + " | ".join(header) + " |",
        "| "
        + " | ".join("---:" if i in right else "---" for i in range(len(header)))
        + " |",
        *("| " + " | ".join(line) + " |" for line in lines),
    ]


def _front_matter(
    scores: Scores, training: dict[str, Any], options: CardOptions
) -> list[str]:
    for value, pattern in (
        (options.hf_dataset, DATASET_ID),
        (options.licence, LICENSE_ID),
    ):
        if not pattern.fullmatch(value):
            msg = f"not a valid front matter id: {value!r}"
            raise ValueError(msg)
    datasets = dict.fromkeys([options.hf_dataset, *training.get("source_datasets", [])])
    lines = [
        "---",
        f"base_model: {MODEL_ID}",
        f"license: {options.licence}",
        "language:",
        *(f"- {x}" for x in LANGUAGES),
        "datasets:",
        *(f"- {x}" for x in datasets),
        "tags:",
        "- text-to-sql",
        "- sql",
        "pipeline_tag: text-generation",
        "library_name: transformers",
        "model-index:",
        f"- name: {NAME}",
        "  results:",
    ]
    for language in sorted(scores.human_languages(), key=LANGUAGES.index):
        found = scores.spider[language]
        dataset = (
            "type: Marchanjo/spider-pt"
            if language == "pt"
            else "type: dreamerdeo/multispider, config: with_English_value, split: dev"
        )
        lines += [
            "  - task: {type: text-generation}",
            f"    dataset: {{name: Spider dev {language}, {dataset}}}",
            (
                "    metrics: [{type: accuracy, name: execution accuracy,"
                f" value: {round(100 * found.second_accuracy, 1)}}}]"
            ),
        ]
    return [*lines, "---", ""]


def headline(scores: Scores) -> list[str]:
    human = scores.human
    if human is None:
        msg = "no human-checked language is scored for both models"
        raise ValueError(msg)
    text = (
        f"Spider dev, {len(scores.human_languages())} human-checked languages:"
        f" {percent(human.first_accuracy)} → {percent(human.second_accuracy)}"
        f" execution accuracy ({signed(human.difference)} points)."
    )
    if bird := scores.bird:
        text += (
            f" BIRD dev: {percent(bird.first_accuracy)} →"
            f" {percent(bird.second_accuracy)}"
            f" ({signed(bird.difference)})."
        )
    return [f"**{text}**", ""]


def comparison(scores: Scores) -> list[str]:
    if not (bird := scores.bird):
        return []
    base, tuned = (
        round(100 * x, 1) for x in (bird.first_accuracy, bird.second_accuracy)
    )
    return [birdtable.lead(tuned), "", *birdtable.table(base, tuned), ""]


def _links(options: CardOptions) -> list[str]:
    links = (
        ("Demo", options.demo_url),
        ("Training data", f"{HF}/datasets/{options.hf_dataset}"),
        ("Code and eval", options.code_url),
        ("Kaggle notebook", options.notebook_url),
    )
    return [" · ".join(f"[{x}]({url})" for x, url in links if url), ""]


def _quickstart(training: dict[str, Any], options: CardOptions) -> list[str]:
    found = VERSION.search(str(training.get("requirements", "")))
    needs = f"transformers {found[1]} or newer and " if found else ""
    code = cardcode.QUICKSTART.replace("@MODEL@", options.model_id).replace(
        "@SYSTEM@", SYSTEM_PROMPTS[DEFAULT_PROMPT_VERSION]
    )
    return [
        "## Quickstart",
        "",
        (
            f"Needs {needs}one GPU with 16 GB. The scores below were decoded on"
            f" {options.tuned_gpu}."
        ),
        "",
        "```python",
        code.rstrip("\n"),
        "```",
        "",
        (
            "Run the generated SQL with read-only access. The model was not trained to"
            " refuse writes."
        ),
        "",
    ]


def _schema_builder() -> list[str]:
    code = cardcode.SCHEMA.replace("@VALUES@", str(VALUES_PER_COLUMN))
    return [
        "```python",
        code.replace("@CHARS@", str(VALUE_CHARS)).rstrip("\n"),
        "```",
    ]


def _prompt_format() -> list[str]:
    words = {3: "three"}.get(VALUES_PER_COLUMN, str(VALUES_PER_COLUMN))
    return [
        "## Prompt format",
        "",
        "One user turn and no system turn. Decode greedily with thinking off.",
        "",
        "```text",
        "{SYSTEM text from the quickstart}",
        "",
        "Database schema:",
        "{CREATE TABLE statements, each followed by example values per column}",
        "",
        "Hint: {evidence, or None}",
        "",
        "Question: {question in any language}",
        "```",
        "",
        (
            "The schema is the CREATE TABLE text from `sqlite_master`. After each table"
            " come"
            f" comment lines with up to {words} distinct values per column, as in the"
            " quickstart. Values stay as the database stores them, so a German question"
            " can"
            " match the English value 'France'."
        ),
        "",
        "<details>",
        "<summary>Build the schema text from a SQLite file</summary>",
        "",
        *_schema_builder(),
        "",
        "</details>",
        "",
    ]


def _adapter(options: CardOptions) -> list[str]:
    if not options.adapter_subfolder:
        return []
    code = (
        cardcode.ADAPTER
        .replace("@BASE@", MODEL_ID)
        .replace("@MODEL@", options.model_id)
        .replace("@SUB@", options.adapter_subfolder)
    )
    return [
        "<details>",
        "<summary>Load the LoRA adapter on its own</summary>",
        "",
        (
            f"The adapter sits in the `{options.adapter_subfolder}` folder. PEFT needs"
            " the class it was trained on."
        ),
        "",
        "```python",
        code.rstrip("\n"),
        "```",
        "",
        "</details>",
        "",
    ]


def _results(scores: Scores) -> list[str]:
    human = scores.human
    count = f"{scores.questions:,}"

    def row(name: str, found: Difference | None, mark: str = "") -> list[str]:
        if found is None:
            return [f"{name}{mark}", count, "pending", "pending", "pending"]
        return [
            f"{name}{mark}",
            f"{found.questions:,}",
            percent(found.first_accuracy),
            f"**{percent(found.second_accuracy)}**",
            _interval(found),
        ]

    lines = [row(f"Spider dev, {NAMES[x]}", scores.spider.get(x)) for x in HUMAN]
    if human is not None:
        lines.append([
            f"**Average, {len(scores.human_languages())} languages above**",
            f"{human.questions:,}",
            percent(human.first_accuracy),
            f"**{percent(human.second_accuracy)}**",
            f"**{_interval(human)}**",
        ])
    lines += [
        row(f"Spider dev, {NAMES[x]}", scores.spider.get(x), " ¹")
        for x in scores.machine_languages()
    ]
    if bird := scores.bird:
        lines.append(row("BIRD dev, English", bird))
    hardest = scores.largest_gain()
    return [
        "## Results",
        "",
        (
            "Execution accuracy: a query counts as right when it returns the same rows"
            " as the"
            " gold query. Change is in points, with its paired bootstrap 95% interval."
        ),
        "",
        *_table(
            ["Test set", "Questions", BASE, NAME, "Change [95% CI]"],
            lines,
            range(1, 4),
        ),
        "",
        (
            "¹ Our own machine translation of Spider dev, not checked by people. Read"
            " it as a"
            " rough guide."
        ),
        "",
        *(
            [
                (
                    f"The gain is largest on Spider's {level_name(hardest.hardness)}"
                    f" questions:"
                    f" {signed(hardest.second_accuracy - hardest.first_accuracy)}"
                    f" points"
                    f" ({percent(hardest.first_accuracy)} →"
                    f" {percent(hardest.second_accuracy)})."
                ),
                "",
                (
                    "![Accuracy by Spider hardness level,"
                    f" {scores.count_word()} languages pooled](hardness.png)"
                ),
                "",
            ]
            if hardest
            else []
        ),
    ]


def _training(
    training: dict[str, Any], rows: list[dict[str, Any]], options: CardOptions
) -> list[str]:
    counts = Counter(str(r["source"]) for r in rows)
    parts = [f"{SOURCE_NAMES.get(x, x)} ({n:,})" for x, n in counts.most_common()]
    named = ", ".join(parts[:-1]) + f" and {parts[-1]}" if len(parts) > 1 else parts[0]
    translated = len({r["language"] for r in rows}) - 1
    modules = training.get("target_modules", "")
    projections = ALL_PROJECTIONS_TEXT if modules == ALL_PROJECTIONS else modules
    config = (
        f" (config `{training['data_config']}`)" if "data_config" in training else ""
    )
    return [
        "## Training",
        "",
        (
            f"- **Data:** {len(rows):,} rows from {len({r['db_id'] for r in rows}):,}"
            f" databases:"
            f" {named}. Spider questions and hard BIRD questions were translated into"
            f" {translated} languages with Adaption's Adaptive Data. Details are on the"
            f" [dataset card]({HF}/datasets/{options.hf_dataset}){config}."
        ),
        (
            f"- **Method:** LoRA on Adaption's AutoScientist. Rank {training['rank']},"
            f" alpha"
            f" {training['alpha']}, dropout {training['dropout']}, {projections}."
            f" {training['epochs']} epoch, {training['steps']} steps, learning rate"
            f" {_rate(training['learning_rate'])}, loss on the completion only."
        ),
        "",
    ]


def _context(scores: Scores) -> list[str]:
    omni = next(e for e in birdtable.PUBLISHED if e.model == OMNISQL)
    text = (
        f"For context on BIRD dev: {omni.model}, a model nearly twice this size,"
        f" reports"
        f" {omni.score:.1f}% in its own pipeline ([paper]({omni.url}), Table 4)."
    )
    if scores.omnisql is not None:
        text += (
            f" In our harness, with our prompt, it scored {percent(scores.omnisql)}."
            " It was built for its own prompt, so that figure is not a fair comparison."
        )
    return [text]


def _notes(scores: Scores, options: CardOptions) -> list[str]:
    different = options.base_gpu != options.tuned_gpu
    hardware = (
        (
            "Both models got the same prompt and FP16 greedy decoding, but on different"
            f" GPUs: {BASE} on {options.base_gpu}, {NAME} on {options.tuned_gpu}."
            " Batch sizes differed too. This can flip a few greedy answers."
        )
        if different
        else "Both models got the same prompt and FP16 greedy decoding."
    )
    notes = [
        "No Spider dev or BIRD dev database appears in the training rows.",
        (
            "The prompt and the training mix were chosen by their Spider dev scores,"
            " and BIRD dev errors shaped the prompt. Neither is a sealed test."
        ),
        (
            "Spider dev and BIRD dev have been public for years and may be in"
            " Qwen3.5's pretraining. That affects both models alike."
        ),
        hardware,
        (
            "The scorer follows the execution check of Spider's test-suite-sql-eval on"
            " the"
            " original databases only. It is not test-suite accuracy. The answer is the"
            " last SQL block, cut at its first statement."
        ),
        TEST_SOURCES,
        *_context(scores),
    ]
    if previous := scores.previous:
        old = (
            f"Our first release scored {percent(previous.spider)} on the"
            f" {previous.languages}-language average"
        )
        old += (
            f" and {percent(previous.bird)} on BIRD dev."
            if previous.bird is not None
            else "."
        )
        notes.append(old)
    return [
        "## Evaluation notes",
        "",
        *(f"- {x}" for x in notes),
        "",
        (
            f"The scorer and the commands to rerun every number here are in the [code"
            f" repository]({options.code_url})."
        ),
        "",
    ]


def build_card(
    scores: Scores,
    training: dict[str, Any],
    rows: list[dict[str, Any]],
    options: CardOptions,
) -> str:
    """Return the card text."""
    licence = LICENCE_NAMES.get(options.data_licence, options.data_licence)
    weights = WEIGHT_LICENCES.get(options.licence, options.licence)
    body = [
        f"# {NAME}",
        "",
        (
            f"A {birdtable.OUR_PARAMS:g}B model that writes SQLite queries from"
            f" questions in"
            f" {len(LANGUAGES)} languages. It is [{BASE}]({HF}/{MODEL_ID}) with a LoRA"
            " fine-tune, merged."
        ),
        "",
        *headline(scores),
        *comparison(scores),
        *_links(options),
        (
            "![Execution accuracy of Qwen3.5-4B and SQLinguist-4B per language and"
            " on BIRD dev](accuracy.png)"
        ),
        "",
        *_quickstart(training, options),
        *_prompt_format(),
        *_adapter(options),
        *_results(scores),
        *_training(training, rows, options),
        "## Limitations",
        "",
        *(f"- {x}" for x in LIMITATIONS),
        "",
        *_notes(scores, options),
        "## Licence",
        "",
        f"Weights: {weights}. Training data: {licence}, see the dataset card.",
        "",
        "## Citation",
        "",
        "```bibtex",
        CITATION,
        "```",
        "",
        (
            "Test data: Spider ([Yu et al., 2018](https://aclanthology.org/D18-1425/)),"
            " MultiSpider ([Dou et al., 2023](https://doi.org/10.1609/aaai.v37i11.26499)),"
            " BIRD ([Li et al., 2023](https://arxiv.org/abs/2305.03111))."
        ),
        "",
    ]
    return "\n".join([*_front_matter(scores, training, options), *body])


def _labelled(value: str) -> tuple[str, Path]:
    label, _, path = value.partition("=")
    if not label or not path:
        msg = f"expected LABEL=PATH, got {value!r}"
        raise argparse.ArgumentTypeError(msg)
    return label, Path(path)


def _train_rows(training: dict[str, Any], folder: Path) -> list[dict[str, Any]]:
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


def check_disjoint(rows: list[dict[str, Any]], dev: set[str]) -> None:
    """Raise when a training row comes from a database a test set also uses."""
    if found := {row["db_id"] for row in rows} & dev:
        msg = f"train and dev sets share databases: {', '.join(sorted(found))}"
        raise ValueError(msg)


def _data_licence(card: Path) -> str:
    """Read the license key from a dataset card's front matter."""
    text = card.read_text(encoding="utf-8")
    front = re.match(r"---\r?\n(.*?)\r?\n---", text, re.DOTALL)
    found = front and re.search(r"^license:\s*(\S+)\s*$", front[1], re.MULTILINE)
    if not found:
        msg = f"no license in the front matter of {card}"
        raise ValueError(msg)
    return str(found[1]).strip("\"'")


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
    _ = parser.add_argument("--dataset-card", type=Path, required=True)
    _ = parser.add_argument("--previous", type=Path)
    _ = parser.add_argument("--bird", type=_labelled, action="append", default=[])
    _ = parser.add_argument("--bird-dev", type=Path)
    for flag in ("code-url", "demo-url", "notebook-url", "adapter-subfolder"):
        _ = parser.add_argument(f"--{flag}", default="")
    _ = parser.add_argument("--base-gpu", default=DEFAULT_GPU)
    _ = parser.add_argument("--tuned-gpu", default=DEFAULT_GPU)
    args = parser.parse_args(argv)
    training = json.loads(args.training.read_text(encoding="utf-8"))
    rows = _train_rows(training, args.training.parent)
    dev = db_ids_of(args.dev_json)
    if args.bird_dev:
        dev |= {x["db_id"] for x in read_dev(args.bird_dev)}
    check_disjoint(rows, dev)
    scores = collect(
        load(args.base),
        load(args.tuned),
        load_hardness(args.dev_json),
        {label: load(path) for label, path in args.bird},
        load(args.previous) if args.previous else None,
    )
    options = CardOptions(
        args.hf_dataset,
        args.license,
        args.model_id,
        _data_licence(args.dataset_card),
        args.code_url,
        args.demo_url,
        args.notebook_url,
        args.adapter_subfolder,
        args.base_gpu,
        args.tuned_gpu,
    )
    write_charts(scores, args.out)
    _ = (args.out / "README.md").write_text(
        build_card(scores, training, rows, options), encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
