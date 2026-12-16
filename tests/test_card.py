"""The model card: front matter, comparison, quickstart and the evaluation notes."""

import re
import sqlite3
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

import pytest

from sqlpilot.card import CardOptions, build_card, check_disjoint
from sqlpilot.pilot import SYSTEM_PROMPTS, build_prompt, schema_of
from sqlpilot.scores import collect

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

LABELS = ["easy", "medium", "hard", "extra"] * 5
OPTIONS = CardOptions(
    hf_dataset="someone/data",
    licence="apache-2.0",
    model_id="someone/model",
    data_licence="cc-by-sa-4.0",
    code_url="https://example.org/code",
    base_gpu="an RTX 4090",
    tuned_gpu="a Kaggle T4",
)
TRAINING: dict[str, Any] = {
    "rank": 16,
    "alpha": 32,
    "dropout": 0.05,
    "target_modules": "q, k, v, o, gate, up and down projections",
    "epochs": 1,
    "steps": 100,
    "learning_rate": 0.0003,
    "source_datasets": ["seeklhy/SynSQL-2.5M"],
}
ROWS = [
    {"source": "spider", "db_id": "a", "language": "en"},
    {"source": "spider", "db_id": "b", "language": "de"},
    {"source": "synsql", "db_id": "c", "language": "en"},
]


def _rows(language: str, every: int, count: int = 20) -> list[Any]:
    return [
        {
            "id": i,
            "language": language,
            "prediction": "",
            "gold": "",
            "correct": i % every == 0,
            "seconds": 1.0,
        }
        for i in range(count)
    ]


def _card(
    options: CardOptions = OPTIONS, languages: tuple[str, ...] = ("en", "de")
) -> str:
    base = [r for x in languages for r in _rows(x, 4)]
    tuned = [r for x in languages for r in _rows(x, 2)]
    bird = {"Qwen3.5-4B": _rows("bird", 4, 40), "SQLinguist-4B": _rows("bird", 2, 40)}
    scores = collect(base, tuned, LABELS, bird, previous=_rows("en", 3))
    return build_card(scores, TRAINING, ROWS, options)


def test_the_front_matter_has_only_the_agreed_tags() -> None:
    front = _card().split("---")[1]
    assert "- text-to-sql\n- sql\n" in front
    for word in ("adaption", "autoscientist", "multilingual"):
        assert word not in front.lower()
    assert "base_model: Qwen/Qwen3.5-4B" in front
    assert "value: 50.0" in front


def test_the_first_screen_has_the_headline_and_the_bird_comparison() -> None:
    card = _card()
    first = card.split("## Quickstart")[0]
    assert "**At 4B, SQLinguist-4B scores 50.0% on BIRD dev: ahead of" in first
    assert "| Model | Size | BIRD dev | Source |" in first
    assert "| **SQLinguist-4B** | **4B** | **50.0%** | **our harness** |" in first
    assert "Our two rows are from our harness." in first


def test_the_evaluation_notes_keep_the_facts_a_reader_needs() -> None:
    notes = _card().split("## Evaluation notes")[1]
    assert "Neither is a sealed test." in notes
    assert "BIRD dev errors shaped the prompt" in notes
    assert (
        "on different GPUs: Qwen3.5-4B on an RTX 4090, SQLinguist-4B on a Kaggle T4"
        in notes
    )
    assert "Our first release scored" in notes


def test_one_gpu_for_both_models_drops_the_different_gpu_note() -> None:
    options = replace(OPTIONS, base_gpu="a Kaggle T4")
    assert "different GPUs" not in _card(options)


def test_a_language_with_scores_for_one_model_only_reads_pending() -> None:
    base = [*_rows("en", 4), *_rows("vi", 4)]
    scores = collect(base, _rows("en", 2), LABELS, {})
    card = build_card(scores, TRAINING, ROWS, OPTIONS)
    assert "| Spider dev, Vietnamese | 20 | pending | pending | pending |" in card
    assert "| Spider dev, English | 20 | 25.0% |" in card


def test_an_unscored_machine_language_has_no_row_in_the_card() -> None:
    card = _card(languages=("en", "it"))
    assert "| Spider dev, Italian ¹ |" in card
    assert "Hindi" not in card.split("## Results")[1].split("## Training")[0]
    assert "| Spider dev, Hindi" not in card


def _quickstart(card: str) -> str:
    found = re.search(
        r"```python\n(import re.*?)\n```\n\nRun the generated", card, re.DOTALL
    )
    assert found
    return str(found[1])


def test_the_quickstart_prompt_is_the_pilot_prompt_with_the_v2_system_text() -> None:
    code = _quickstart(_card())
    start = code.index("SYSTEM = ")
    stop = code.index("text = tokenizer")
    names: dict[str, Any] = {}
    exec(code[start:stop], names)  # ruff: ignore[exec] - runs the card's own snippet
    expected = f"{SYSTEM_PROMPTS['v2']}\n\n" + build_prompt(
        names["schema"], names["question"]
    )
    assert names["user"] == expected
    assert 'model_id = "someone/model"' in code
    _ = compile(code, "snippet", "exec")


def test_the_schema_snippet_builds_the_schema_the_pilot_scores(tmp_path: Path) -> None:
    db = tmp_path / "a.sqlite"
    connection = sqlite3.connect(db)
    _ = connection.execute('CREATE TABLE singer (id INTEGER, "full name" TEXT, n TEXT)')
    _ = connection.execute(
        "INSERT INTO singer VALUES (1, 'Ann  B', NULL), (2, 'Bo', NULL)"
    )
    connection.commit()
    connection.close()
    card = _card()
    code = re.search(r"```python\n(import sqlite3.*?)\n```", card, re.DOTALL)
    assert code
    names: dict[str, Any] = {}
    exec(code[1], names)  # ruff: ignore[exec] - runs the card's own snippet
    found = cast("Callable[[str], str]", names["schema_of"])(str(db))
    assert found == schema_of(db, "v2")


def test_a_training_database_shared_with_dev_is_refused() -> None:
    with pytest.raises(ValueError, match="a"):
        check_disjoint(ROWS, {"a"})
    check_disjoint(ROWS, {"z"})


def test_an_unsafe_dataset_id_is_refused() -> None:
    with pytest.raises(ValueError, match="front matter"):
        _ = _card(replace(OPTIONS, hf_dataset="bad id\n- x"))
