"""The demo page, built from small fake prediction files."""

import json
import re
from typing import TYPE_CHECKING

import pytest

from sqlpilot.demo import build, main

if TYPE_CHECKING:
    from pathlib import Path

    from sqlpilot.summary import Prediction

QUESTIONS = [f"question {'x' * i}" for i in range(14)]
QUESTIONS[3] = "<script>"


def preds(language: str, correct: list[bool], tag: str) -> list[Prediction]:
    return [
        {
            "id": i,
            "language": language,
            "prediction": f"{tag} sql {i}",
            "gold": f"gold sql {i}",
            "correct": ok,
            "seconds": 1.0,
        }
        for i, ok in enumerate(correct)
    ]


def fixtures() -> tuple[list[Prediction], list[Prediction]]:
    base = preds("en", [False] * 12 + [True, True], "base") + preds(
        "it", [False] * 14, "base"
    )
    tuned = preds("en", [True] * 10 + [False, False, True, False], "tuned") + preds(
        "it", [True] * 14, "tuned"
    )
    return base, tuned


def view(page: str, n: int) -> str:
    match = re.search(
        rf'<section class="view" id="v{n}">(.*?)</section>', page, re.DOTALL
    )
    assert match
    return str(match.group(1))


def test_overview_and_one_view_per_language_with_machine_made_marked() -> None:
    page = build(*fixtures(), QUESTIONS, {}, ("it",))
    assert len(re.findall(r'<section class="view"', page)) == 3
    assert page.count('type="radio"') == 3
    assert "#r2:checked ~ #v2 { display: block; }" in page
    overview = view(page, 0)
    assert "it (machine-translated)" in overview
    assert "<td>en</td><td>14.3%</td><td>78.6%</td><td>14</td>" in overview


def test_examples_are_the_eight_shortest_wins_and_two_shortest_failures() -> None:
    en = view(build(*fixtures(), QUESTIONS, {}, ()), 1)
    assert en.count('class="ex"') == 8
    assert en.count('class="ex fail"') == 2
    wins, failures = (
        en.split('class="ex fail"', 1)[0],
        en.split('class="ex fail"', 1)[1],
    )
    assert "tuned sql 0" in wins
    assert "tuned sql 7" in wins
    assert "tuned sql 8" not in wins
    assert "tuned sql 9" not in wins
    assert "base sql 0" in wins
    assert "gold sql 0" in wins
    assert "both wrong" in failures
    assert "tuned sql 10" in failures
    assert "tuned sql 11" in failures
    assert "tuned sql 13" not in failures


def test_long_text_is_clipped_with_the_full_text_in_a_title() -> None:
    page = build(*fixtures(), QUESTIONS, {}, ())
    assert 'title="tuned sql 0"' in page
    assert "text-overflow: ellipsis" in page
    assert "overflow: hidden" in page


def test_text_from_the_data_is_escaped() -> None:
    base, tuned = fixtures()
    tuned[0]["prediction"] = 'x" onmouseover="<b>'
    page = build(base, tuned, QUESTIONS, {}, ())
    assert "<script>" not in page
    assert "&lt;script&gt;" in page
    assert "<b>" not in page.replace("<b>question", "").replace("<b>gold", "").replace(
        "<b>base", ""
    ).replace("<b>tuned", "")


def test_a_question_id_without_a_question_is_an_error() -> None:
    with pytest.raises(ValueError, match="no question"):
        _ = build(*fixtures(), QUESTIONS[:5], {}, ())


def test_main_writes_a_page(tmp_path: Path) -> None:
    base, tuned = fixtures()
    for name, rows in (("base", base), ("tuned", tuned)):
        _ = (tmp_path / f"{name}.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows), encoding="utf-8"
        )
    dev = tmp_path / "dev.json"
    _ = dev.write_text(
        json.dumps([{"question": q} for q in QUESTIONS]), encoding="utf-8"
    )
    italian = tmp_path / "dev_it.json"
    _ = italian.write_text(
        json.dumps([{"question": f"domanda {i}"} for i in range(14)]), encoding="utf-8"
    )
    main([
        str(tmp_path / "base.jsonl"),
        str(tmp_path / "tuned.jsonl"),
        "--dev-json",
        str(dev),
        "--out",
        str(tmp_path / "out"),
        "--extra",
        f"it={italian}",
        "--machine-made",
        "it",
    ])
    page = (tmp_path / "out" / "index.html").read_text(encoding="utf-8")
    assert "it (machine-translated)" in page
    assert "http" not in page
    assert "domanda 0" in view(page, 2)
    assert "question" not in view(page, 2).replace("<b>question</b>", "")


def test_a_language_without_a_dev_source_is_a_clear_error(tmp_path: Path) -> None:
    rows = preds("en", [True] * 3, "base") + preds("it", [True] * 3, "base")
    for name in ("base", "tuned"):
        _ = (tmp_path / f"{name}.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows), encoding="utf-8"
        )
    dev = tmp_path / "dev.json"
    _ = dev.write_text(
        json.dumps([{"question": q} for q in QUESTIONS]), encoding="utf-8"
    )
    with pytest.raises(SystemExit) as caught:
        main([
            str(tmp_path / "base.jsonl"),
            str(tmp_path / "tuned.jsonl"),
            "--dev-json",
            str(dev),
            "--out",
            str(tmp_path / "out"),
        ])
    assert caught.value.code == 2


def test_a_language_view_shows_that_language_and_marks_an_english_fallback() -> None:
    base = preds("en", [False] * 3, "base") + preds("de", [False] * 3, "base")
    tuned = preds("en", [True] * 3, "tuned") + preds("de", [True] * 3, "tuned")
    english = ["how many", "list names", "show ages"]
    german = ["wie viele", "Namen auflisten"]
    page = build(base, tuned, english, {"de": german}, ())
    de = view(page, 2)
    assert "wie viele" in de
    assert "Namen auflisten" in de
    assert "how many" not in de
    assert "show ages" in de
    assert de.count("English text") == 1
    assert "wie viele" not in view(page, 1)
