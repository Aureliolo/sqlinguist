"""Print accuracy per language with paired bootstrap intervals from a predictions file.

Usage: pilot-summary PREDICTIONS_JSONL
       pilot-summary --compare BASE_JSONL TUNED_JSONL [--by-hardness DEV_JSON]
"""

import argparse
import json
import math
import random
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, NotRequired, TypedDict, cast

from sqlpilot.hardness import hardness

if TYPE_CHECKING:
    from collections.abc import Sequence

BASELINE = "en"
HARDNESS_COLUMNS = (
    "language  hardness  questions  base  tuned  difference (points)  95% interval"
)
RESAMPLES = 2000
SEED = 0
LEVELS = ("easy", "medium", "hard", "extra")
METRIC = "Metric: execution accuracy, test-suite-sql-eval exec_eval, original database"


class Prediction(TypedDict):
    id: int
    language: str
    prediction: str
    gold: str
    correct: bool
    seconds: float
    error: NotRequired[str]


@dataclass(frozen=True)
class LanguageSummary:
    language: str
    questions: int
    accuracy: float
    interval: tuple[float, float]
    gap: float
    gap_interval: tuple[float, float]
    median_seconds: float
    out_of_memory: int


def load(path: Path) -> list[Prediction]:
    with path.open(encoding="utf-8") as lines:
        return [cast("Prediction", json.loads(line)) for line in lines if line.strip()]


def _interval(samples: list[float]) -> tuple[float, float]:
    ordered = sorted(samples)
    last = len(ordered) - 1
    return ordered[round(0.025 * last)], ordered[round(0.975 * last)]


def accuracy_interval(outcomes: Sequence[bool]) -> tuple[float, float]:
    """Bootstrap 95% interval of the accuracy of one model."""
    rng = random.Random(SEED)  # ruff: ignore[suspicious-non-cryptographic-random-usage] - resampling, not security
    size = len(outcomes)
    draws = (rng.choices(outcomes, k=size) for _ in range(RESAMPLES))
    return _interval([sum(draw) / size for draw in draws])


def summarise(predictions: list[Prediction]) -> list[LanguageSummary]:
    """Summarise each language over the question ids that every language answered."""
    languages = list(dict.fromkeys(p["language"] for p in predictions))
    if BASELINE not in languages:
        msg = f"no {BASELINE} predictions to compare against"
        raise ValueError(msg)
    correct = {language: dict[int, bool]() for language in languages}
    seconds = {language: dict[int, float]() for language in languages}
    failed = {language: set[int]() for language in languages}
    for p in predictions:
        correct[p["language"]][p["id"]] = p["correct"]
        seconds[p["language"]][p["id"]] = p["seconds"]
        if p.get("error") == "oom":
            failed[p["language"]].add(p["id"])
    ids = sorted(set(correct[BASELINE]).intersection(*correct.values()))
    outcomes = {language: [correct[language][i] for i in ids] for language in languages}

    rng = random.Random(SEED)  # ruff: ignore[suspicious-non-cryptographic-random-usage] - resampling, not security
    resamples = [rng.choices(range(len(ids)), k=len(ids)) for _ in range(RESAMPLES)]
    accuracy = {
        language: [
            sum(outcomes[language][i] for i in draw) / len(ids) for draw in resamples
        ]
        for language in languages
    }
    summaries: list[LanguageSummary] = []
    for language in [BASELINE, *(x for x in languages if x != BASELINE)]:
        point = sum(outcomes[language]) / len(ids)
        gaps = [
            a - b for a, b in zip(accuracy[language], accuracy[BASELINE], strict=True)
        ]
        summaries.append(
            LanguageSummary(
                language=language,
                questions=len(ids),
                accuracy=point,
                interval=_interval(accuracy[language]),
                gap=point - sum(outcomes[BASELINE]) / len(ids),
                gap_interval=_interval(gaps),
                median_seconds=statistics.median(seconds[language][i] for i in ids),
                out_of_memory=len(failed[language].intersection(ids)),
            )
        )
    return summaries


@dataclass(frozen=True)
class Mcnemar:
    language: str
    only_first: int
    only_second: int
    p_value: float


def mcnemar(first: list[Prediction], second: list[Prediction]) -> list[Mcnemar]:
    """Exact two-sided McNemar test per language on the shared questions."""
    right = [
        {(p["language"], p["id"]): p["correct"] for p in predictions}
        for predictions in (first, second)
    ]
    results: list[Mcnemar] = []
    for language in dict.fromkeys(p["language"] for p in first):
        shared = [k for k in right[0] if k[0] == language and k in right[1]]
        only_first = sum(right[0][k] and not right[1][k] for k in shared)
        only_second = sum(right[1][k] and not right[0][k] for k in shared)
        total = only_first + only_second
        tail = sum(math.comb(total, i) for i in range(min(only_first, only_second) + 1))
        results.append(
            Mcnemar(language, only_first, only_second, min(1.0, 2 * tail / 2**total))
        )
    return results


@dataclass(frozen=True)
class Difference:
    language: str
    questions: int
    first_accuracy: float
    second_accuracy: float
    difference: float
    interval: tuple[float, float]
    test: Mcnemar


def paired_interval(a: Sequence[bool], b: Sequence[bool]) -> tuple[float, float]:
    """Paired bootstrap 95% interval of the mean of b minus a."""
    rng = random.Random(SEED)  # ruff: ignore[suspicious-non-cryptographic-random-usage] - resampling, not security
    size = len(a)
    draws = [rng.choices(range(size), k=size) for _ in range(RESAMPLES)]
    return _interval([sum(b[i] - a[i] for i in draw) / size for draw in draws])


def clustered_interval(
    ids: Sequence[int], a: Sequence[bool], b: Sequence[bool]
) -> tuple[float, float]:
    """Paired bootstrap interval of b minus a, resampling whole question ids."""
    rng = random.Random(SEED)  # ruff: ignore[suspicious-non-cryptographic-random-usage] - resampling, not security
    clusters: dict[int, list[int]] = {}
    for position, question in enumerate(ids):
        clusters.setdefault(question, []).append(position)
    groups = [(len(m), sum(b[i] - a[i] for i in m)) for m in clusters.values()]
    draws = [rng.choices(groups, k=len(groups)) for _ in range(RESAMPLES)]
    return _interval([sum(s for _, s in d) / sum(n for n, _ in d) for d in draws])


def shared(
    first: list[Prediction], second: list[Prediction]
) -> tuple[list[Prediction], list[Prediction]]:
    """Keep only the (language, id) pairs that both files answered."""
    keys = {(p["language"], p["id"]) for p in first} & {
        (p["language"], p["id"]) for p in second
    }
    return (
        [p for p in first if (p["language"], p["id"]) in keys],
        [p for p in second if (p["language"], p["id"]) in keys],
    )


def compare(first: list[Prediction], second: list[Prediction]) -> list[Difference]:
    """Per language, second minus first accuracy with a paired bootstrap interval."""
    right = [
        {(p["language"], p["id"]): p["correct"] for p in predictions}
        for predictions in (first, second)
    ]
    results: list[Difference] = []
    for test in mcnemar(first, second):
        ids = sorted(
            i
            for language, i in right[0]
            if language == test.language and (language, i) in right[1]
        )
        if not ids:
            continue
        a = [right[0][test.language, i] for i in ids]
        b = [right[1][test.language, i] for i in ids]
        results.append(
            Difference(
                test.language,
                len(ids),
                sum(a) / len(ids),
                sum(b) / len(ids),
                (sum(b) - sum(a)) / len(ids),
                paired_interval(a, b),
                test,
            )
        )
    return results


def pooled(first: list[Prediction], second: list[Prediction]) -> Difference:
    """Every language as one group, with an interval that resamples whole question ids.

    The McNemar p-value is nan, since one question's languages are not independent.
    """
    right = [
        {(p["language"], p["id"]): p["correct"] for p in predictions}
        for predictions in (first, second)
    ]
    keys = sorted(k for k in right[0] if k in right[1])
    a = [right[0][k] for k in keys]
    b = [right[1][k] for k in keys]
    only = Mcnemar(
        "all",
        sum(x and not y for x, y in zip(a, b, strict=True)),
        sum(y and not x for x, y in zip(a, b, strict=True)),
        math.nan,
    )
    return Difference(
        "all",
        len(keys),
        sum(a) / len(keys),
        sum(b) / len(keys),
        (sum(b) - sum(a)) / len(keys),
        clustered_interval([i for _, i in keys], a, b),
        only,
    )


def load_hardness(dev_json: Path) -> list[str]:
    """Label each item of a Spider dev file by its parsed `sql`, in file order."""
    items = json.loads(dev_json.read_text(encoding="utf-8"))
    return [hardness(item["sql"]) for item in items]


@dataclass(frozen=True)
class HardnessRow:
    language: str
    hardness: str
    questions: int
    first_accuracy: float
    second_accuracy: float
    interval: tuple[float, float]


def _row_interval(
    keys: list[tuple[str, int]],
    first: dict[tuple[str, int], bool],
    second: dict[tuple[str, int], bool],
    *,
    clustered: bool,
) -> tuple[float, float]:
    a = [first[k] for k in keys]
    b = [second[k] for k in keys]
    if clustered:
        return clustered_interval([i for _, i in keys], a, b)
    return paired_interval(a, b)


def by_hardness(
    first: list[Prediction],
    second: list[Prediction],
    labels: Sequence[str],
    *,
    pooled: bool = False,
) -> list[HardnessRow]:
    """Per language and level, both accuracies on the questions both files answered.

    A question id is its index in the dev file that labels came from. With pooled,
    one group of rows over every language, named "all", whose interval resamples
    question ids so a question's languages stay together.
    """
    right = [
        {(p["language"], p["id"]): p["correct"] for p in predictions}
        for predictions in (first, second)
    ]
    out_of_range = sorted({i for _, i in right[0] if not 0 <= i < len(labels)})
    if out_of_range:
        msg = f"question id {out_of_range[0]} has no label among {len(labels)}"
        raise ValueError(msg)
    rows: list[HardnessRow] = []
    names = ["all"] if pooled else list(dict.fromkeys(p["language"] for p in first))
    for language in names:
        for level in LEVELS:
            keys = [
                key
                for key in right[0]
                if (pooled or key[0] == language)
                and key in right[1]
                and labels[key[1]] == level
            ]
            if keys:
                rows.append(
                    HardnessRow(
                        language,
                        level,
                        len(keys),
                        sum(right[0][k] for k in keys) / len(keys),
                        sum(right[1][k] for k in keys) / len(keys),
                        _row_interval(keys, right[0], right[1], clustered=pooled),
                    )
                )
    return rows


def order(languages: Sequence[str], machine_made: Sequence[str]) -> list[str]:
    """Human-translated languages first, then the machine-made ones."""
    return [x for x in languages if x not in machine_made] + [
        x for x in languages if x in machine_made
    ]


def join_names(names: Sequence[str]) -> str:
    return " and ".join([", ".join(names[:-1]), names[-1]] if len(names) > 1 else names)


def percent(value: float) -> str:
    return f"{100 * value:.1f}%"


def signed(value: float) -> str:
    return f"{100 * value:+.1f}"


def _line(row: LanguageSummary) -> str:
    return "  ".join([
        row.language,
        str(row.questions),
        percent(row.accuracy),
        f"[{percent(row.interval[0])}, {percent(row.interval[1])}]",
        signed(row.gap),
        f"[{signed(row.gap_interval[0])}, {signed(row.gap_interval[1])}]",
        f"{row.median_seconds:.2f}",
        str(row.out_of_memory),
    ])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("predictions", type=Path, nargs="?")
    _ = parser.add_argument(
        "--compare", type=Path, nargs=2, metavar=("BASE", "TUNED"), help="two files"
    )
    _ = parser.add_argument(
        "--by-hardness",
        type=Path,
        metavar="DEV_JSON",
        help="with --compare: add accuracy per hardness level, from MultiSpider dev_en",
    )
    args = parser.parse_args(argv)
    if bool(args.predictions) == bool(args.compare):
        parser.error("give one predictions file, or --compare BASE TUNED")
    if args.by_hardness and not args.compare:
        parser.error("--by-hardness needs --compare")
    if args.compare:
        base, tuned = (load(path) for path in args.compare)
        columns = (
            "language  questions  base  tuned  difference (points)  95% interval  "
            "only base right  only tuned right  McNemar p"
        )
        lines = [METRIC, columns]
        lines.extend(
            "  ".join([
                d.language,
                str(d.questions),
                percent(d.first_accuracy),
                percent(d.second_accuracy),
                signed(d.difference),
                f"[{signed(d.interval[0])}, {signed(d.interval[1])}]",
                str(d.test.only_first),
                str(d.test.only_second),
                f"{d.test.p_value:.4f}",
            ])
            for d in compare(base, tuned)
        )
        if args.by_hardness:
            lines.extend([
                "",
                HARDNESS_COLUMNS,
                *(
                    "  ".join([
                        h.language,
                        h.hardness,
                        str(h.questions),
                        percent(h.first_accuracy),
                        percent(h.second_accuracy),
                        signed(h.second_accuracy - h.first_accuracy),
                        f"[{signed(h.interval[0])}, {signed(h.interval[1])}]",
                    ])
                    for h in by_hardness(base, tuned, load_hardness(args.by_hardness))
                ),
            ])
        print("\n".join(lines))  # ruff: ignore[print] - the command's output
        return
    header = [
        "language",
        "questions",
        "accuracy",
        "95% interval",
        "gap to en (points)",
        "gap interval",
        "median s/question",
        "out of memory",
    ]
    lines = [METRIC, "  ".join(header)]
    lines.extend(_line(row) for row in summarise(load(args.predictions)))
    print("\n".join(lines))  # ruff: ignore[print] - the command's output
