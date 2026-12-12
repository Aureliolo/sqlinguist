"""Print accuracy per language with paired bootstrap intervals from a predictions file.

Usage: pilot-summary PREDICTIONS_JSONL
       pilot-summary --compare BASE_JSONL TUNED_JSONL
"""

import argparse
import json
import math
import random
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import NotRequired, TypedDict, cast

BASELINE = "en"
RESAMPLES = 2000
SEED = 0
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
        rng = random.Random(SEED)  # ruff: ignore[suspicious-non-cryptographic-random-usage] - resampling, not security
        draws = [rng.choices(range(len(ids)), k=len(ids)) for _ in range(RESAMPLES)]
        gaps = [sum(b[i] - a[i] for i in draw) / len(ids) for draw in draws]
        results.append(
            Difference(
                test.language,
                len(ids),
                sum(a) / len(ids),
                sum(b) / len(ids),
                (sum(b) - sum(a)) / len(ids),
                _interval(gaps),
                test,
            )
        )
    return results


def _percent(value: float) -> str:
    return f"{100 * value:.1f}%"


def _signed(value: float) -> str:
    return f"{100 * value:+.1f}"


def _line(row: LanguageSummary) -> str:
    return "  ".join([
        row.language,
        str(row.questions),
        _percent(row.accuracy),
        f"[{_percent(row.interval[0])}, {_percent(row.interval[1])}]",
        _signed(row.gap),
        f"[{_signed(row.gap_interval[0])}, {_signed(row.gap_interval[1])}]",
        f"{row.median_seconds:.2f}",
        str(row.out_of_memory),
    ])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("predictions", type=Path, nargs="?")
    _ = parser.add_argument(
        "--compare", type=Path, nargs=2, metavar=("BASE", "TUNED"), help="two files"
    )
    args = parser.parse_args(argv)
    if bool(args.predictions) == bool(args.compare):
        parser.error("give one predictions file, or --compare BASE TUNED")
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
                _percent(d.first_accuracy),
                _percent(d.second_accuracy),
                _signed(d.difference),
                f"[{_signed(d.interval[0])}, {_signed(d.interval[1])}]",
                str(d.test.only_first),
                str(d.test.only_second),
                f"{d.test.p_value:.4f}",
            ])
            for d in compare(base, tuned)
        )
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
