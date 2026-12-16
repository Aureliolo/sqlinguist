"""Write the repository README and the submission draft from prediction files.

Usage: sqlpilot-release-text BASE TUNED --dev-json DEV_EN --training TRAINING_JSON
       --readme README.md --submission submission.md [--previous JSONL]
       [--bird LABEL=PATH ...]
The labels and the inputs are those of sqlpilot-card, whose texts share these numbers.
"""

import argparse
import json
from pathlib import Path
from typing import Any

from sqlpilot import birdtable, cardcode
from sqlpilot.adaption import BIRD, SPIDER, Stage, load_stages, totals
from sqlpilot.card import comparison, headline
from sqlpilot.scores import (
    LANGUAGES,
    MACHINE,
    NAME,
    NAMES,
    Scores,
    collect,
    level_name,
)
from sqlpilot.summary import (
    Difference,
    join_names,
    load,
    load_hardness,
    percent,
    signed,
)

MODEL_URL = "https://huggingface.co/Aureliolo/SQLinguist-4B"
DATASET_URL = "https://huggingface.co/datasets/Aureliolo/sqlinguist-spider-multilingual"
KAGGLE_MODEL_URL = "https://www.kaggle.com/models/aureliolo/sqlinguist-4b"
NOTEBOOK_URL = "https://www.kaggle.com/code/aureliolo/sqlinguist-4b-rerun"
CODE_URL = "https://github.com/Aureliolo/sqlinguist"
DEMO_URL = "https://huggingface.co/spaces/Aureliolo/sqlinguist-demo"
README_LINKS = (
    ("Model", MODEL_URL),
    ("Training data", DATASET_URL),
    ("Demo", DEMO_URL),
    ("Kaggle notebook", NOTEBOOK_URL),
)
SUBMISSION_LINKS = (
    ("Model", MODEL_URL),
    ("Training data", DATASET_URL),
    ("Kaggle model", KAGGLE_MODEL_URL),
    ("Kaggle notebook", NOTEBOOK_URL),
    ("Code", CODE_URL),
    ("Demo", DEMO_URL),
)
KEEP_IN_MIND = (
    "No test database appears in training. Spider dev and BIRD dev guided our choices"
    " of prompt and data mix, so neither is a sealed test. Training and test both"
    " come from Spider and BIRD, so these are in-domain gains. The scorer is public,"
    " and a Kaggle notebook reruns a scored sample."
)
WHAT_IS_HERE = (
    (
        "Data",
        "`sqlpilot-data`",
        (
            "Picks Spider and BIRD train questions, prepares them for translation,"
            " checks"
            " the translations and builds the training file"
        ),
    ),
    (
        "Evaluation",
        "`pilot-kaggle`",
        (
            "Runs a model on every dev question on a Kaggle T4 and writes one"
            " prediction"
            " file per model"
        ),
    ),
    (
        "Local evaluation",
        "`src/sqlpilot/pilot.py`",
        "The same run on a local GPU with at least 14 GB free",
    ),
    (
        "Reports",
        "`sqlpilot-card`",
        (
            "Turns prediction files into the results tables, charts, demo page and"
            " model"
            " card"
        ),
    ),
)


def _links(links: tuple[tuple[str, str], ...]) -> str:
    return " · ".join(f"[{name}]({url})" for name, url in links)


def readme(scores: Scores) -> str:
    """Return the repository README."""
    table = [
        "| Part | Command | What it does |",
        "| --- | --- | --- |",
        *(f"| {a} | {b} | {c} |" for a, b, c in WHAT_IS_HERE),
    ]
    lines = [
        "# SQLinguist",
        "",
        (
            f"Code and evaluation for [{NAME}]({MODEL_URL}), a"
            f" {birdtable.OUR_PARAMS:g}B model that writes SQLite queries from"
            f" questions in {len(LANGUAGES)} languages."
        ),
        "",
        *headline(scores),
        *comparison(scores),
        _links(README_LINKS),
        "",
        (
            "![Execution accuracy of Qwen3.5-4B and SQLinguist-4B per language and on"
            " BIRD dev](docs/accuracy.png)"
        ),
        "",
        (
            "To use the model, start with the quickstart on its"
            f" [model card]({MODEL_URL}#quickstart). This repo is for rebuilding the"
            " data and checking the scores."
        ),
        "",
        "## What is here",
        "",
        *table,
        "",
    ]
    return "\n".join(lines) + "\n" + cardcode.README_TAIL.replace("@MODEL@", MODEL_URL)


def _gains(scores: Scores) -> str:
    gains = [scores.spider[x].difference for x in scores.human_languages()]
    low, high = min(gains), max(gains)
    if low > 0:
        return (
            f"Every one of those {scores.count_word()} languages gains between"
            f" {100 * low:.1f} and {100 * high:.1f} points."
        )
    return f"The change per language runs from {signed(low)} to {signed(high)} points."


def _interval(found: Difference) -> str:
    low, high = found.interval
    return f"interval {signed(low)} to {signed(high)}"


def _results(scores: Scores) -> list[str]:
    human, bird = scores.human, scores.bird
    if human is None or bird is None:
        msg = "the submission needs the human-checked average and BIRD dev"
        raise ValueError(msg)
    names = join_names([NAMES[x] for x in scores.human_languages()])
    text = (
        f"**Results.** Execution accuracy rises from {percent(human.first_accuracy)}"
        f" to {percent(human.second_accuracy)} on Spider dev, pooled over {names}"
        f" ({signed(human.difference)} points, 95% {_interval(human)})."
        f" {_gains(scores)}"
        " On BIRD dev, a harder English benchmark with messier databases, it rises"
        f" from {percent(bird.first_accuracy)} to {percent(bird.second_accuracy)}"
        f" ({signed(bird.difference)}, {_interval(bird)})."
    )
    if (hardest := scores.largest_gain()) is not None:
        text += (
            f" The largest gain is on Spider's {level_name(hardest.hardness)}"
            f" questions: {percent(hardest.first_accuracy)} to"
            f" {percent(hardest.second_accuracy)}."
        )
    return [text, ""]


def _data(stages: list[Stage], training: dict[str, Any]) -> list[str]:
    by_source = {s.source: s for s in stages}
    total = totals(stages)
    picked = join_names([
        f"{by_source[x].sent:,} {y}"
        for x, y in ((SPIDER, "Spider"), (BIRD, "hard BIRD"))
        if x in by_source
    ])
    new = join_names([NAMES[x] for x in MACHINE])
    return [
        (
            "**Data, built with Adaptive Data.** There is little multilingual"
            f" text-to-SQL training data, so we made it. We picked {picked} train"
            " questions and sent them to Adaption's Adaptive Data for translation"
            f" into {total.languages} languages. Before upload, each value from the SQL"
            " that the question names, such as a city or a number, became a"
            " placeholder, so it could not be translated away. Afterwards a script put"
            " the values back and dropped translations that lost one, came back"
            f" unchanged, or used the wrong script. Of {total.returned:,} translations"
            f" returned, {total.kept:,} passed. Added to English Spider, BIRD and"
            f" SynSQL-2.5M rows, this gave {training['rows']:,} training rows. The"
            f" dataset is public, with a test set for {new}, where none existed."
        ),
        "",
    ]


def submission(scores: Scores, stages: list[Stage], training: dict[str, Any]) -> str:
    """Return the submission draft."""
    if scores.bird is None:
        msg = "the submission needs BIRD dev"
        raise ValueError(msg)
    tuned = round(100 * scores.bird.second_accuracy, 1)
    base = round(100 * scores.bird.first_accuracy, 1)
    lines = [
        "# Submission",
        "",
        "## Title",
        "",
        birdtable.title(tuned),
        "",
        "## Idea description",
        "",
        (
            "Most people who could ask a database a question do not write SQL, and"
            " many of them do not ask in English. Small open models write decent SQL"
            f" from English questions and get worse in other languages. {NAME} is"
            " Qwen3.5-4B tuned to write SQLite queries from questions in"
            f" {len(LANGUAGES)} languages. It runs on one 16 GB GPU."
        ),
        "",
        *_results(scores),
        birdtable.lead(tuned),
        "",
        *birdtable.table(base, tuned),
        "",
        *_data(stages, training),
        (
            "**Training, on AutoScientist.** Adaption's AutoScientist trained a LoRA"
            f" adapter on Qwen3.5-4B (rank {training['rank']}, {training['epochs']}"
            f" epoch, {training['steps']} steps). We merged it and published both."
        ),
        "",
        f"**What to keep in mind.** {KEEP_IN_MIND}",
        "",
        "## Links",
        "",
        *(f"- {name}: {url}" for name, url in SUBMISSION_LINKS),
    ]
    return "\n".join(lines) + "\n"


def _labelled(value: str) -> tuple[str, Path]:
    label, _, path = value.partition("=")
    return label, Path(path)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("base", type=Path)
    _ = parser.add_argument("tuned", type=Path)
    _ = parser.add_argument("--dev-json", type=Path, required=True)
    _ = parser.add_argument("--training", type=Path, required=True)
    _ = parser.add_argument("--readme", type=Path, required=True)
    _ = parser.add_argument("--submission", type=Path, required=True)
    _ = parser.add_argument("--previous", type=Path)
    _ = parser.add_argument("--bird", type=_labelled, action="append", default=[])
    args = parser.parse_args(argv)
    training: dict[str, Any] = json.loads(args.training.read_text(encoding="utf-8"))
    scores = collect(
        load(args.base),
        load(args.tuned),
        load_hardness(args.dev_json),
        {label: load(path) for label, path in args.bird},
        load(args.previous) if args.previous else None,
    )
    stages = load_stages(training, args.training.parent)
    _ = args.readme.write_text(readme(scores), encoding="utf-8", newline="\n")
    _ = args.submission.write_text(
        submission(scores, stages, training), encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
