"""What Adaption's tools did in the release: counts from the build files, and the text.

Usage: stages = load_stages(training, folder); section(stages, training)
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
from sqlpilot.summary import join_names

if TYPE_CHECKING:
    from pathlib import Path

ORIGINAL = "original"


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


def sentence(stages: list[Stage]) -> str:
    """One sentence on what Adaptive Data translated, for the submission."""
    if not stages:
        return ""
    sent = join_names([f"{s.sent:,} {s.source}" for s in stages])
    return (
        f"Adaption's Adaptive Data translated {sent} questions into"
        f" {len(_languages(stages))} languages."
    )


def _table(stages: list[Stage]) -> list[str]:
    head = [
        "Language",
        *(f"{s.source} {x}" for s in stages for x in ("returned", "kept")),
    ]
    rows = [
        [
            f"{NAMES.get(x, x)} ({x})",
            *(f"{n[x]:,}" for s in stages for n in (s.returned, s.kept)),
        ]
        for x in _languages(stages)
    ]
    total = [
        "All languages",
        *(f"{sum(n.values()):,}" for s in stages for n in (s.returned, s.kept)),
    ]
    return [
        "| " + " | ".join(line) + " |"
        for line in (head, ["---"] * len(head), *rows, total)
    ]


def section(
    stages: list[Stage], training: dict[str, Any], *, tuning: bool = True
) -> list[str]:
    """Return the How Adaption was used section, or nothing without stages."""
    if not stages:
        return []
    languages = len(_languages(stages))
    returned = sum(sum(s.returned.values()) for s in stages)
    kept = sum(sum(s.kept.values()) for s in stages)
    asked = sum(s.sent * languages for s in stages)
    sent = join_names([f"{s.sent:,} {s.source}" for s in stages])
    settings = [
        f"{label} {training[key]:g}"
        if isinstance(training[key], float)
        else f"{label} {training[key]}"
        for key, label in (
            ("rank", "rank"),
            ("alpha", "alpha"),
            ("epochs", "epochs"),
            ("learning_rate", "learning rate"),
        )
        if key in training
    ]
    steps = f", {training['steps']} steps" if "steps" in training else ""
    run = (
        f" Run id: {training['autoscientist_run']}."
        if "autoscientist_run" in training
        else ""
    )
    return [
        "## How Adaption was used",
        "",
        (
            f"- Adaptive Data: {sent} questions were uploaded in raw processing mode"
            f" for translation into {languages} languages. A value in the gold SQL"
            " became a placeholder before the upload and was put back afterwards."
            f" {asked - returned:,} of {asked:,} requested translations did not come"
            f" back. Of the {returned:,} that did, our checks dropped"
            f" {returned - kept:,} (a lost or invented placeholder, text left"
            f" unchanged, the wrong script or a lost SQL value) and kept {kept:,}."
        ),
        *(
            [
                (
                    "- AutoScientist: trained the LoRA adapter on Qwen3.5-4B"
                    f"{' with ' + join_names(settings) if settings else ''}"
                    f"{steps}"
                    f" on the final training file of {training.get('rows', 0):,} rows."
                    f"{run}"
                )
            ]
            if tuning
            else []
        ),
        "",
        *_table(stages),
        "",
    ]
