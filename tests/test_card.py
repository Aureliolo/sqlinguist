"""The model card: front matter, tables, training keys, usage, contamination line."""

import json
from typing import TYPE_CHECKING

import pytest

from sqlpilot.card import main
from sqlpilot.pilot import SYSTEM_PROMPT, build_prompt

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

EASY = {
    "select": [False, [[0, [0, 1, False], None]]],
    "from": {"table_units": [["table_unit", 0]], "conds": []},
    "where": [],
    "groupBy": [],
    "having": [],
    "orderBy": [],
    "limit": None,
    "intersect": None,
    "except": None,
    "union": None,
}


def _predictions(path: Path, every: int) -> Path:
    rows = [
        {
            "id": i,
            "language": language,
            "prediction": "",
            "gold": "",
            "correct": i % every == 0,
            "seconds": 1.0,
        }
        for language in ("en", "de", "it")
        for i in range(20)
    ]
    _ = path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _run(
    tmp_path: Path,
    training: dict[str, object],
    train_dbs: Sequence[str] | None = ("train_db",),
    *extra: str,
) -> str:
    dev = tmp_path / "dev.json"
    _ = dev.write_text(
        json.dumps([{"sql": EASY, "db_id": "dev_db"}] * 20), encoding="utf-8"
    )
    if train_dbs is not None:
        rows = tmp_path / "rows.jsonl"
        _ = rows.write_text(
            "".join(json.dumps({"db_id": db}) + "\n" for db in train_dbs),
            encoding="utf-8",
        )
        training = {**training, "train_file": str(rows)}
    info = tmp_path / "training.json"
    _ = info.write_text(json.dumps(training), encoding="utf-8")
    out = tmp_path / "card"
    main([
        str(_predictions(tmp_path / "base.jsonl", 4)),
        str(_predictions(tmp_path / "tuned.jsonl", 2)),
        "--dev-json",
        str(dev),
        "--training",
        str(info),
        "--hf-dataset",
        "someone/data",
        "--model-id",
        "someone/model",
        "--license",
        "apache-2.0",
        "--out",
        str(out),
        "--machine-made",
        "it",
        *extra,
    ])
    for name in ("accuracy.png", "hardness.png"):
        assert (out / name).read_bytes().startswith(b"\x89PNG")
    return (out / "README.md").read_text(encoding="utf-8")


def test_front_matter_for_a_full_model_and_for_an_adapter(tmp_path: Path) -> None:
    full = _run(tmp_path, {})
    head = full.split("---")[1]
    assert "base_model: Qwen/Qwen3.5-4B" in head
    assert "license: apache-2.0" in head
    assert "- someone/data" in head
    assert "library_name: transformers" in head
    assert "lora" not in head
    assert "pipeline_tag: text-generation" in head
    assert "- en\n- de\n- it\n" in head
    assert "value: 50.0" in head
    adapter = _run(tmp_path, {}, ("train_db",), "--adapter").split("---")[1]
    assert "library_name: peft" in adapter
    assert "- lora" in adapter


def test_machine_made_results_sit_below_the_public_ones(tmp_path: Path) -> None:
    card = _run(tmp_path, {})
    assert "greedy" in card
    assert "| German (de) | 20 | 25.0% | 50.0% | +25.0 | [" in card
    machine = card.index("### Machine-translated test sets")
    assert card.index("| German (de) | 20") < machine < card.index("Italian (it)")
    assert "| German (de) | easy | 20 |" in card
    assert card.index("#### Machine-translated test sets") > card.index("| easy |")


def test_training_prints_only_the_keys_given(tmp_path: Path) -> None:
    card = _run(tmp_path, {"rank": 16, "platform": "Kaggle", "unknown": "x"})
    assert "- LoRA rank: 16" in card
    assert "- Platform: Kaggle" in card
    assert "Epochs" not in card
    assert "unknown" not in card
    assert "## Training" not in _run(tmp_path, {})


def test_usage_carries_the_pilot_prompt_text(tmp_path: Path) -> None:
    card = _run(tmp_path, {})
    assert SYSTEM_PROMPT in card
    assert build_prompt("{schema}", "{question}") in card.replace("\\n", "\n")
    assert "inside the user turn" in card
    assert '"someone/model", dtype=torch.float16' in card
    assert "THIS_REPOSITORY" not in card
    assert "PeftModel" not in card
    adapter = _run(tmp_path, {}, ("train_db",), "--adapter")
    assert 'PeftModel.from_pretrained(model, "someone/model")' in adapter


def test_the_card_states_that_no_database_is_shared(tmp_path: Path) -> None:
    card = _run(tmp_path, {})
    assert "appears in the training rows" in card
    assert "Spider only, with SQLite databases only" in card


@pytest.mark.parametrize(
    ("train_dbs", "message"),
    [
        (None, "needs train_file"),
        (["dev_db"], "share databases: dev_db"),
        (["train_db", "dev_db"], "share databases: dev_db"),
        ([], "no training rows"),
    ],
)
def test_the_card_is_refused_without_a_clean_contamination_check(
    tmp_path: Path, train_dbs: list[str] | None, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _ = _run(tmp_path, {}, train_dbs)
    assert not (tmp_path / "card" / "README.md").exists()
