"""The second dataset release: the v2 config, its card and its refusals."""

import json
from typing import TYPE_CHECKING, Any

import pytest

from sqlpilot.v2release import V2_FILE, write_v2

if TYPE_CHECKING:
    from pathlib import Path


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _live(folder: Path) -> Path:
    live = folder / "live"
    first = {"language": "en", "english_fallback": False}
    _write(live / "data/train.jsonl", [first, {**first, "language": "de"}])
    _write(live / "data/dev_it.jsonl", [{"language": "it", "english_fallback": False}])
    _ = (live / "README.md").write_text("STALE-README", encoding="utf-8")
    return live


def _training(folder: Path, db: str = "concert_singer") -> Path:
    rows = [
        ("spider", "CC BY-SA 4.0", "en", db),
        ("bird", "CC BY-SA 4.0", "de", "california_schools"),
        ("synsql", "Apache-2.0", "en", "x_db"),
    ]
    _write(
        folder / "train-final/manifest.jsonl",
        [
            {"row": i, "source": s, "licence": li, "language": lang, "db_id": d}
            for i, (s, li, lang, d) in enumerate(rows)
        ],
    )
    _write(
        folder / "train-final/train-raw.jsonl",
        [{"prompt": f"p{i}", "completion": f"c{i}"} for i in range(len(rows))],
    )
    info = folder / "training.json"
    _ = info.write_text(
        json.dumps({
            "train_file": "train-final/manifest.jsonl",
            "source_datasets": ["seeklhy/SynSQL-2.5M"],
        }),
        encoding="utf-8",
    )
    return info


def test_the_v2_file_joins_manifest_and_raw_rows_by_position(tmp_path: Path) -> None:
    out = tmp_path / "out"
    write_v2(_live(tmp_path), _training(tmp_path), out)
    rows = [
        json.loads(x) for x in (out / V2_FILE).read_text(encoding="utf-8").splitlines()
    ]
    assert [r["prompt"] for r in rows] == ["p0", "p1", "p2"]
    assert rows[1] == {
        "source": "bird",
        "language": "de",
        "db_id": "california_schools",
        "licence": "CC BY-SA 4.0",
        "prompt": "p1",
        "completion": "c1",
    }
    assert (out / "data/train.jsonl").exists()
    assert (out / "data/dev_it.jsonl").exists()


def test_the_card_has_a_v2_config_licences_and_rows_per_language(
    tmp_path: Path,
) -> None:
    out = tmp_path / "out"
    write_v2(_live(tmp_path), _training(tmp_path), out)
    card = (out / "README.md").read_text(encoding="utf-8")
    front = card.split("---")[1]
    assert "license: cc-by-sa-4.0" in front
    assert "- config_name: v2" in front
    assert "- config_name: default" in front
    assert "- config_name: dev_it" in front
    assert "    path: data/v2.jsonl" in front
    assert "- seeklhy/SynSQL-2.5M" in front
    assert "- xlangai/spider" in front
    assert "| Spider train | CC BY-SA 4.0 | 1 | 1 |" in card
    assert "| SynSQL-2.5M | Apache-2.0 | 1 | 1 |" in card
    assert "| English | 2 | | German | 1 |" in card
    assert "multilingual" not in front
    assert "BIRD dev's formula_1 database is removed too" in card
    assert "STALE-README" not in card


def test_a_training_row_from_formula_1_stops_the_release(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="formula_1"):
        write_v2(_live(tmp_path), _training(tmp_path, "formula_1"), tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_a_row_licence_without_an_id_stops_the_release(tmp_path: Path) -> None:
    info = _training(tmp_path)
    manifest = tmp_path / "train-final/manifest.jsonl"
    rows = [json.loads(x) for x in manifest.read_text(encoding="utf-8").splitlines()]
    rows[0]["licence"] = "Proprietary"
    _write(manifest, rows)
    with pytest.raises(ValueError, match="no known id"):
        write_v2(_live(tmp_path), info, tmp_path / "out")


def test_a_manifest_and_raw_file_of_different_lengths_are_refused(
    tmp_path: Path,
) -> None:
    info = _training(tmp_path)
    _write(
        tmp_path / "train-final/train-raw.jsonl", [{"prompt": "p", "completion": "c"}]
    )
    with pytest.raises(ValueError, match="train-raw has 1"):
        write_v2(_live(tmp_path), info, tmp_path / "out")
