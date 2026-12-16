"""What Adaption's tools did in the release: counts from the build files, and the text.

Usage: stages = load_stages(training, folder), then totals(stages) and translation_table(stages)
The training JSON key adaptive_data lists one entry per translation job, each with a
source name and the paths (relative to the training JSON's folder) of the upload
(job), the service's download (translated) and the checked rows (joined). An optional
picked path names the rows chosen before the upload, for the cap per database.
"""

import json
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlpilot.release import NAMES

if TYPE_CHECKING:
    from pathlib import Path

ORIGINAL = "original"
SPIDER = "Spider"
BIRD = "BIRD"


@dataclass(frozen=True)
class Stage:
    source: str
    sent: int
    returned: Counter[str]
    kept: Counter[str]
    per_database: int = 0


def _lines(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_stages(training: dict[str, Any], folder: Path) -> list[Stage]:
    """Count one stage per translation job from its three files."""
    stages: list[Stage] = []
    for entry in training.get("adaptive_data", []):
        returned = Counter(
            str(row["target_language_code"]).partition("-")[0]
            for row in _lines(folder / entry["translated"])
            if row["target_language_code"] != ORIGINAL
        )
        kept = Counter(str(row["language"]) for row in _lines(folder / entry["joined"]))
        picked = (
            Counter(
                str(row["db_id"]) for row in _lines(folder / entry.get("picked", ""))
            )
            if "picked" in entry
            else Counter[str]()
        )
        stages.append(
            Stage(
                str(entry["source"]),
                len(_lines(folder / entry["job"])),
                returned,
                kept,
                max(picked.values(), default=0),
            )
        )
    return stages


def _languages(stages: list[Stage]) -> list[str]:
    found = {x for stage in stages for x in stage.returned}
    return sorted(
        found, key=lambda x: list(NAMES).index(x) if x in NAMES else len(NAMES)
    )


@dataclass(frozen=True)
class Totals:
    languages: int
    asked: int
    returned: int
    kept: int
    sent: int


def totals(stages: list[Stage]) -> Totals:
    """Return the language count and the asked, returned and kept translations."""
    languages = len(_languages(stages))
    return Totals(
        languages,
        sum(s.sent * languages for s in stages),
        sum(sum(s.returned.values()) for s in stages),
        sum(sum(s.kept.values()) for s in stages),
        sum(s.sent for s in stages),
    )


def translation_table(stages: list[Stage]) -> list[str]:
    """Return the per-language table of translations returned and kept."""
    head = [
        "Language",
        *(f"{s.source} {x}" for s in stages for x in ("returned", "kept")),
    ]
    rows = [
        [
            NAMES.get(x, x),
            *(f"{n[x]:,}" for s in stages for n in (s.returned, s.kept)),
        ]
        for x in _languages(stages)
    ]
    total = [
        "**All**",
        *(f"**{sum(n.values()):,}**" for s in stages for n in (s.returned, s.kept)),
    ]
    align = ["---", *["---:"] * (len(head) - 1)]
    return ["| " + " | ".join(line) + " |" for line in (head, align, *rows, total)]
