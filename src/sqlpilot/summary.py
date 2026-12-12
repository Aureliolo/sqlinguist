"""Print accuracy per language with paired bootstrap intervals from a predictions file.

Usage: pilot-summary PREDICTIONS_JSONL
"""

import argparse
import json
import random
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict, cast

BASELINE = "en"
RESAMPLES = 2000
SEED = 0


class Prediction(TypedDict):
    id: int
    language: str
    prediction: str
    gold: str
    correct: bool
    seconds: float


@dataclass(frozen=True)
class LanguageSummary:
    language: str
    questions: int
    accuracy: float
    interval: tuple[float, float]
    gap: float
    gap_interval: tuple[float, float]
    median_seconds: float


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
    seconds = {language: list[float]() for language in languages}
    for p in predictions:
        correct[p["language"]][p["id"]] = p["correct"]
        seconds[p["language"]].append(p["seconds"])
    ids = sorted(set(correct[BASELINE]).intersection(*correct.values()))
    outcomes = {language: [correct[language][i] for i in ids] for language in languages}

    rng = random.Random(SEED)  # noqa: S311 - resampling, not security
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
                median_seconds=statistics.median(seconds[language]),
            )
        )
    return summaries


def _percent(value: float) -> str:
    return f"{100 * value:.1f}%"


def _signed(value: float) -> str:
    return f"{100 * value:+.1f}"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args(argv)
    header = [
        "language",
        "questions",
        "accuracy",
        "95% interval",
        "gap to en (points)",
        "gap interval",
        "median s/question",
    ]
    print(*header, sep="  ")  # noqa: T201 - the command's output
    for row in summarise(load(args.predictions)):
        print(  # noqa: T201 - the command's output
            row.language,
            row.questions,
            _percent(row.accuracy),
            f"[{_percent(row.interval[0])}, {_percent(row.interval[1])}]",
            _signed(row.gap),
            f"[{_signed(row.gap_interval[0])}, {_signed(row.gap_interval[1])}]",
            f"{row.median_seconds:.2f}",
            sep="  ",
        )
