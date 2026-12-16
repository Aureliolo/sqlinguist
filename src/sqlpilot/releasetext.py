"""Write the README results and the submission draft from prediction files.

Usage: sqlpilot-release-text BASE TUNED --training training.json --readme README.md
    --submission submission.md [--previous V1] [--bird LABEL=PATH ...]
"""

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlpilot.adaption import Stage, load_stages, section, sentence
from sqlpilot.card import (
    SELECTION_NOTE,
    bird_lead,
    gap_points,
    gap_reading,
    language_name,
    plain_name,
)
from sqlpilot.summary import (
    Difference,
    Prediction,
    compare,
    join_names,
    load,
    order,
    percent,
    pooled,
    shared,
    signed,
)

NAME = "SQLinguist-4B"
BIRD = "bird"
LINKS = (
    ("Hugging Face model", "https://huggingface.co/Aureliolo/SQLinguist-4B"),
    (
        "Hugging Face dataset",
        "https://huggingface.co/datasets/Aureliolo/sqlinguist-spider-multilingual",
    ),
    ("Kaggle model", "https://www.kaggle.com/models/aureliolo/sqlinguist-4b"),
    (
        "Kaggle notebook (reruns a short scored sample)",
        "https://www.kaggle.com/code/aureliolo/sqlinguist-4b-rerun",
    ),
    ("Code repository", "https://github.com/Aureliolo/sqlinguist"),
    ("Demo page", "https://huggingface.co/spaces/Aureliolo/sqlinguist-demo"),
)
SOURCE_NAMES = {"spider": "Spider", "bird": "BIRD", "synsql": "SynSQL-2.5M"}


@dataclass(frozen=True)
class Inputs:
    base: list[Prediction]
    tuned: list[Prediction]
    previous: list[Prediction]
    bird: tuple[tuple[str, list[Prediction]], ...]
    machine_made: tuple[str, ...]
    training: dict[str, Any]
    manifest: list[dict[str, Any]]
    expected_languages: int | None = None
    stages: tuple[Stage, ...] = ()


def _label(language: str, machine_made: tuple[str, ...]) -> str:
    note = ", machine-translated test set" if language in machine_made else ""
    return f"{plain_name(language)} ({language}){note}"


def _row(*cells: str) -> str:
    return "| " + " | ".join(cells) + " |"


def _interval(low: float, high: float) -> str:
    return f"[{signed(low)}, {signed(high)}]"


def _change(found: Difference) -> str:
    return f"{signed(found.difference)} {_interval(*found.interval)}"


def _human(rows: list[Prediction], machine_made: tuple[str, ...]) -> list[Prediction]:
    return [p for p in rows if p["language"] not in machine_made]


def _bird_rows(rows: list[Prediction]) -> list[Prediction]:
    return [p for p in rows if p["language"] == BIRD]


def _accuracy(rows: list[Prediction]) -> float:
    return sum(p["correct"] for p in rows) / len(rows)


def _is_vote(label: str) -> bool:
    return "vote" in label.lower() or "voting" in label.lower()


def _check_complete(inputs: Inputs) -> None:
    base = Counter(p["language"] for p in inputs.base if p["language"] != BIRD)
    tuned = Counter(p["language"] for p in inputs.tuned if p["language"] != BIRD)
    if inputs.expected_languages not in {None, len(tuned)}:
        msg = (
            f"the title and note name {inputs.expected_languages} languages but the"
            f" scores hold {len(tuned)}: {sorted(tuned)}"
        )
        raise ValueError(msg)
    if base != tuned or len(set(tuned.values())) > 1:
        msg = (
            "base and tuned must hold the same languages with the same question"
            f" count in each (base {dict(base)}, tuned {dict(tuned)})"
        )
        raise ValueError(msg)


def _reading(found: Difference) -> str:
    low, high = found.interval
    if low > 0:
        return "ahead, with the interval above zero"
    if high < 0:
        return "behind, with the interval below zero"
    return "level within noise, with the interval spanning zero"


def _spider_pair(
    first: list[Prediction], second: list[Prediction]
) -> tuple[list[Prediction], list[Prediction]]:
    return shared(
        [p for p in first if p["language"] != BIRD],
        [p for p in second if p["language"] != BIRD],
    )


def _pooled_human(
    inputs: Inputs, first: list[Prediction], second: list[Prediction]
) -> Difference:
    a, b = _spider_pair(first, second)
    return pooled(
        _human(a, inputs.machine_made),
        _human(b, inputs.machine_made),
    )


def _manifest_counts(inputs: Inputs) -> Counter[str]:
    return Counter(str(r["source"]) for r in inputs.manifest)


def _check_formula(inputs: Inputs) -> None:
    if any(r["db_id"] == "formula_1" for r in inputs.manifest):
        msg = "the training rows still hold formula_1"
        raise ValueError(msg)


def _spider_language_count(inputs: Inputs) -> int:
    return len({str(r["language"]) for r in inputs.manifest if r["source"] == "spider"})


def _training_sentence(inputs: Inputs) -> str:
    _check_formula(inputs)
    counts = _manifest_counts(inputs)
    parts = [
        f"{SOURCE_NAMES.get(source, source)} ({count:,} rows)"
        for source, count in counts.most_common()
    ]
    return (
        f"The model was trained on {len(inputs.manifest):,} rows from"
        f" {join_names(parts)}. The Spider rows are questions in"
        f" {_spider_language_count(inputs)} languages. The BIRD questions that are hard"
        " are also translated, with English hints. formula_1, one of the BIRD dev"
        " databases, is not in the training rows."
    )


def results_section(inputs: Inputs) -> list[str]:
    """Return the README text from Results to the end of Models and data."""
    _check_complete(inputs)
    found = compare(*_spider_pair(inputs.base, inputs.tuned))
    by_language = {d.language: d for d in found}
    languages = order(list(by_language), inputs.machine_made)
    human = _pooled_human(inputs, inputs.base, inputs.tuned)
    questions = max(d.questions for d in found)
    gaps = gap_points(by_language)
    rows = [
        (
            "| Language | Qwen3.5-4B | SQLinguist-4B | Change |"
            " Gap to English, base / tuned |"
        ),
        "| --- | --- | --- | --- | --- |",
        _row(
            "All human-checked languages",
            percent(human.first_accuracy),
            percent(human.second_accuracy),
            signed(human.difference),
            "-",
        ),
        *(
            _row(
                _label(x, inputs.machine_made),
                percent(by_language[x].first_accuracy),
                percent(by_language[x].second_accuracy),
                signed(by_language[x].difference),
                f"{gaps[x][0]:+.1f} / {gaps[x][1]:+.1f}" if x in gaps else "-",
            )
            for x in languages
        ),
    ]
    lines = [
        "## Results",
        "",
        (
            f"Execution accuracy on Spider dev in {len(found)} languages,"
            f" {questions:,} questions per language. Both models got prompt version v2"
            " in one user turn. Change and gap are in points."
        ),
        "",
        *([gap_reading(gaps), ""] if gaps else []),
        SELECTION_NOTE,
        "",
        *rows,
        "",
        (
            f"{join_names([plain_name(x) for x in inputs.machine_made])} questions were"
            " translated by machine and not checked by people, so they are reported"
            " apart. The Change column is computed from the question counts, so it can"
            " differ by 0.1 from the difference of the rounded percentages."
            " The full breakdown, with intervals and per-hardness scores, is in the"
            " model card on Hugging Face."
        ),
        "",
    ]
    lines += _previous_text(inputs)
    lines += _bird_text(inputs)
    lines += section(list(inputs.stages), inputs.training)
    lines += [
        "## Models and data",
        "",
        *(f"- {label}: {url}" for label, url in LINKS),
        "",
        _training_sentence(inputs),
        "",
    ]
    return lines


def _previous_text(inputs: Inputs) -> list[str]:
    if not inputs.previous:
        return []
    old, new = shared(inputs.previous, inputs.tuned)
    both = _pooled_human(inputs, old, new)
    return [
        (
            f"Against the first release of {NAME}, the new model scores"
            f" {percent(both.second_accuracy)} against {percent(both.first_accuracy)}"
            f" pooled over the human-checked languages, {_change(both)} points,"
            f" on the questions both were scored on: {_reading(both)}."
        ),
        "",
    ]


def _bird_text(inputs: Inputs) -> list[str]:
    if not inputs.bird:
        return []
    return [f"{_bird_paragraph(inputs)}", ""]


def _bird_paragraph(inputs: Inputs) -> str:
    greedy = [(k, v) for k, v in inputs.bird if not _is_vote(k)]
    lead = bird_lead(greedy)
    if not lead:
        scores = [
            f"{label} {percent(_accuracy(_bird_rows(rows)))}" for label, rows in greedy
        ]
        lead = f"On BIRD dev: {join_names(scores)}."
    return " ".join(x for x in (lead, _vote_text(inputs).strip()) if x)


def submission(inputs: Inputs) -> list[str]:
    """Return the submission draft: title, idea description and links."""
    _check_complete(inputs)
    found = compare(*_spider_pair(inputs.base, inputs.tuned))
    human = _pooled_human(inputs, inputs.base, inputs.tuned)
    gains = [d.difference for d in found]
    wins = all(d.interval[0] > 0 for d in found)
    training = inputs.training
    names = join_names([language_name(d.language, script=False) for d in found])
    gap_text = gap_reading(gap_points({d.language: d for d in found}))
    above = ", every interval above zero" if wins else ""
    spread = (
        f"the change runs from {signed(min(gains))} to {signed(max(gains))} points"
        f" across {len(found)} languages{above}"
    )
    return [
        "# Submission draft",
        "",
        "## Title",
        f"{NAME}: text-to-SQL in {len(found)} languages",
        "",
        "## Idea description",
        (
            "Most people who could ask a database a question do not write SQL, and"
            " many of them do not ask in English. Small open models write good SQL"
            f" from English questions but lose accuracy in other languages. {NAME}"
            f" is Qwen3.5-4B tuned on questions in {_spider_language_count(inputs)}"
            " languages."
        ),
        "",
        (
            f"{_training_sentence(inputs)}{_adaption_sentence(inputs)} AutoScientist"
            " then fine-tuned Qwen3.5-4B on"
            f" it with a LoRA adapter (rank {training['rank']},"
            f" alpha {training['alpha']}, {training['epochs']} epoch,"
            f" learning rate {training['learning_rate']:g})."
        ),
        "",
        (
            "We score by execution accuracy: a predicted query counts as right when it"
            " returns the same result as the gold query. The test sets are Spider dev"
            f" in {names}."
            " Training and test use different databases, which we checked by database"
            f" name. {SELECTION_NOTE}"
        ),
        "",
        (
            f"Results, base to tuned, with paired bootstrap 95% intervals: {spread}."
            f"{' ' + gap_text if gap_text else ''}"
            f" Pooled over the human-checked languages, accuracy rises from"
            f" {percent(human.first_accuracy)} to {percent(human.second_accuracy)}."
            f"{_previous_sentence(inputs)}{_bird_sentence(inputs)}"
        ),
        "",
        "## Links",
        *(f"- {label}: {url}" for label, url in LINKS),
    ]


def _adaption_sentence(inputs: Inputs) -> str:
    text = sentence(list(inputs.stages))
    return f" {text}" if text else ""


def _previous_sentence(inputs: Inputs) -> str:
    if not inputs.previous:
        return ""
    old, new = shared(inputs.previous, inputs.tuned)
    both = _pooled_human(inputs, old, new)
    return (
        f" Our first release scores {percent(both.first_accuracy)} on the same"
        f" questions, so the retrained model is {_change(both)} points:"
        f" {_reading(both)}."
    )


def _bird_sentence(inputs: Inputs) -> str:
    return f" {_bird_paragraph(inputs)}" if inputs.bird else ""


def _vote_text(inputs: Inputs) -> str:
    votes = [
        f"{label} {percent(_accuracy(_bird_rows(rows)))}"
        for label, rows in inputs.bird
        if _is_vote(label)
    ]
    if not votes:
        return ""
    return f" Voting scores, reported apart from the greedy ones: {join_names(votes)}."


def _labelled(values: list[str]) -> tuple[tuple[str, list[Prediction]], ...]:
    pairs = [v.split("=", 1) for v in values]
    return tuple((label, load(Path(path))) for label, path in pairs)


def replace_region(readme: str, lines: list[str]) -> str:
    """Swap the text from the Results heading up to the Reproduce heading."""
    pattern = re.compile(
        r"^## Results\n.*?(?=^## Reproduce\n)", re.DOTALL | re.MULTILINE
    )
    if not pattern.search(readme):
        msg = "the README has no Results section followed by Reproduce"
        raise ValueError(msg)
    return pattern.sub(lambda _: "\n".join(lines) + "\n", readme, count=1)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("base", type=Path)
    _ = parser.add_argument("tuned", type=Path)
    _ = parser.add_argument("--previous", type=Path)
    _ = parser.add_argument("--bird", action="append", default=[], metavar="LABEL=PATH")
    _ = parser.add_argument("--machine-made", default="it,hi")
    _ = parser.add_argument(
        "--languages",
        type=int,
        help="fail unless the scores hold exactly this many languages",
    )
    _ = parser.add_argument("--training", type=Path, required=True)
    _ = parser.add_argument("--readme", type=Path, required=True)
    _ = parser.add_argument("--submission", type=Path, required=True)
    args = parser.parse_args(argv)
    training: dict[str, Any] = json.loads(args.training.read_text(encoding="utf-8"))
    manifest = [
        json.loads(line)
        for line in (args.training.parent / training["train_file"])
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    inputs = Inputs(
        load(args.base),
        load(args.tuned),
        load(args.previous) if args.previous else [],
        _labelled(args.bird),
        tuple(x for x in args.machine_made.split(",") if x),
        training,
        manifest,
        args.languages,
        tuple(load_stages(training, args.training.parent)),
    )
    readme = args.readme.read_text(encoding="utf-8")
    _ = args.readme.write_text(
        replace_region(readme, results_section(inputs)), encoding="utf-8"
    )
    _ = args.submission.write_text(
        "\n".join(submission(inputs)) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
