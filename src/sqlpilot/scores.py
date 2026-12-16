"""The numbers the release texts and charts share, computed from the score files."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlpilot.summary import (
    Difference,
    HardnessRow,
    Prediction,
    by_hardness,
    compare,
    pooled,
    shared,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

NAME = "SQLinguist-4B"
BASE = "Qwen3.5-4B"
BIRD = "bird"
PREVIOUS = "SQLinguist-4B v1"
OMNISQL = "OmniSQL-7B"
NAMES = {
    "en": "English",
    "de": "German",
    "fr": "French",
    "es": "Spanish",
    "zh": "Chinese",
    "ja": "Japanese",
    "vi": "Vietnamese",
    "pt": "Portuguese",
    "it": "Italian",
    "hi": "Hindi",
}
HUMAN = ("en", "de", "fr", "es", "zh", "ja", "vi", "pt")
MACHINE = ("it", "hi")
LANGUAGES = (
    "en",
    "de",
    "fr",
    "es",
    "ja",
    "zh",
    "vi",
    "pt",
    *MACHINE,
)  # the card's front matter
WORDS = ("no", "one", "two", "three", "four", "five", "six", "seven", "eight")


@dataclass(frozen=True)
class Previous:
    """The first release on the questions the new model was also scored on."""

    languages: int
    spider: float
    bird: float | None


@dataclass(frozen=True)
class Scores:
    """Base against tuned. A language with no file for both models is not in spider."""

    questions: int
    spider: dict[str, Difference]
    human: Difference | None
    bird: Difference | None
    hardness: tuple[HardnessRow, ...]
    previous: Previous | None = None
    omnisql: float | None = None

    def human_languages(self) -> list[str]:
        return [x for x in HUMAN if x in self.spider]

    def machine_languages(self) -> list[str]:
        return [x for x in MACHINE if x in self.spider]

    def largest_gain(self) -> HardnessRow | None:
        """Return the hardness level where tuning gained most points."""
        return max(
            self.hardness,
            key=lambda r: r.second_accuracy - r.first_accuracy,
            default=None,
        )

    def count_word(self) -> str:
        return WORDS[len(self.human_languages())]


def level_name(level: str) -> str:
    """Return a hardness level as it reads in a sentence."""
    return "extra-hard" if level == "extra" else level


def _human(rows: list[Prediction]) -> list[Prediction]:
    return [p for p in rows if p["language"] in HUMAN]


def pooled_human(
    first: list[Prediction], second: list[Prediction]
) -> Difference | None:
    """Pool the human-checked languages both files answered, or None without any."""
    first, second = shared(_human(first), _human(second))
    return pooled(first, second) if first else None


def bird_rows(bird: Mapping[str, list[Prediction]], label: str) -> list[Prediction]:
    return [p for p in bird.get(label, []) if p["language"] == BIRD]


def bird_difference(
    first: list[Prediction], second: list[Prediction]
) -> Difference | None:
    found = compare(*shared(first, second))
    return found[0] if found else None


def accuracy(rows: Sequence[Prediction]) -> float:
    return sum(p["correct"] for p in rows) / len(rows)


def _previous(
    previous: list[Prediction],
    tuned: list[Prediction],
    bird: Mapping[str, list[Prediction]],
) -> Previous | None:
    both = pooled_human(previous, tuned)
    if both is None:
        return None
    old = shared(_human(previous), _human(tuned))[0]
    found = bird_rows(bird, PREVIOUS)
    return Previous(
        len({p["language"] for p in old}),
        both.first_accuracy,
        accuracy(found) if found else None,
    )


def collect(
    base: list[Prediction],
    tuned: list[Prediction],
    labels: Sequence[str],
    bird: Mapping[str, list[Prediction]],
    previous: list[Prediction] | None = None,
) -> Scores:
    """Compare the two models. The labels are Spider's hardness of each dev question."""
    if unknown := sorted({p["language"] for p in tuned} - set(LANGUAGES)):
        msg = f"no known source for languages: {', '.join(unknown)}"
        raise ValueError(msg)
    first, second = shared(base, tuned)
    human = _human(first), _human(second)
    return Scores(
        len(labels),
        {d.language: d for d in compare(first, second)},
        pooled_human(base, tuned),
        bird_difference(bird_rows(bird, BASE), bird_rows(bird, NAME)),
        tuple(by_hardness(*human, labels, pooled=True)),
        _previous(previous, tuned, bird) if previous is not None else None,
        accuracy(bird_rows(bird, OMNISQL)) if bird_rows(bird, OMNISQL) else None,
    )
