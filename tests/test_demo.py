"""The demo page, built from small fake prediction files."""

import json
import re
from typing import TYPE_CHECKING

import pytest

from sqlpilot.demo import build, main
from sqlpilot.summary import compare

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


def view(page: str, n: str) -> str:
    match = re.search(
        rf'<section class="view" id="{n}">(.*?)</section>', page, re.DOTALL
    )
    assert match
    return str(match.group(1))


def test_nav_links_each_view_by_hash_and_opens_it_by_target_without_script() -> None:
    page = build(*fixtures(), QUESTIONS, {}, ("it",))
    assert len(re.findall(r'<section class="view"', page)) == 3
    for name in ("overview", "en", "it"):
        assert f'<a href="#{name}">' in page
    assert '<a href="#it">Italian (machine-translated)</a>' in page
    assert '<a href="#en">English</a>' in page
    assert ".view:target { display: block; }" in page
    assert ".view:target ~ #overview { display: none; }" in page
    assert "#it:target ~ nav" in page
    assert "<script" not in page
    assert 'type="radio"' not in page


def test_header_says_what_the_page_is() -> None:
    page = build(*fixtures(), QUESTIONS, {}, ())
    assert "tuned to write SQL from questions in 2 languages" in page
    assert "<h1>SQL from questions in 2 languages</h1>" in page
    assert "Spider databases" in page


def test_overview_shows_accuracy_bars_and_the_paired_change_per_language() -> None:
    base, tuned = fixtures()
    overview = view(build(base, tuned, QUESTIONS, {}, ("it",)), "overview")
    difference = compare(base, tuned)[0]
    low, high = difference.interval
    assert "English" in overview
    assert "Italian (machine-translated)" in overview
    assert 'class="bar base" style="width:14.3%"' in overview
    assert 'class="bar tuned" style="width:78.6%"' in overview
    assert "14.3% to 78.6%" in overview
    assert f"{100 * difference.difference:+.1f} points" in overview
    assert f"({100 * low:+.1f} to {100 * high:+.1f})" in overview


def test_examples_are_the_eight_shortest_wins_and_two_shortest_failures() -> None:
    en = view(build(*fixtures(), QUESTIONS, {}, ()), "en")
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
    assert "Italian (machine-translated)" in page
    assert "http" not in page
    assert "domanda 0" in view(page, "it")
    assert "question" not in view(page, "it").replace("<b>question</b>", "")


def test_main_reads_a_released_jsonl_extra_file(tmp_path: Path) -> None:
    base, tuned = fixtures()
    for name, rows in (("base", base), ("tuned", tuned)):
        _ = (tmp_path / f"{name}.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows), encoding="utf-8"
        )
    dev = tmp_path / "dev.json"
    _ = dev.write_text(
        json.dumps([{"question": q} for q in QUESTIONS]), encoding="utf-8"
    )
    italian = tmp_path / "dev_it.jsonl"
    _ = italian.write_text(
        "\n".join(json.dumps({"question": f"domanda {i}"}) for i in range(14)),
        encoding="utf-8",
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
    ])
    page = (tmp_path / "out" / "index.html").read_text(encoding="utf-8")
    assert "domanda 0" in view(page, "it")


def test_the_narrow_layout_starts_before_the_overview_columns_are_cut() -> None:
    assert "@media (max-width: 760px)" in build(*fixtures(), QUESTIONS, {}, ())


def test_the_page_says_machine_translated_not_machine_made() -> None:
    page = build(*fixtures(), QUESTIONS, {}, ("it",))
    assert "machine-translated" in page
    assert "machine-made" not in page


def test_an_odd_language_code_is_a_usage_error_not_a_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = preds("en", [True] * 3, "base") + preds("EN", [True] * 3, "base")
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
            "--extra",
            f"EN={dev}",
        ])
    assert caught.value.code == 2
    assert "plain code" in capsys.readouterr().err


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
    de = view(page, "de")
    assert "wie viele" in de
    assert "Namen auflisten" in de
    assert "how many" not in de
    assert "show ages" in de
    assert de.count("English text") == 1
    assert "wie viele" not in view(page, "en")


def test_the_header_counts_the_languages_in_the_data() -> None:
    base = preds("en", [False], "base")
    tuned = preds("en", [True], "tuned")
    assert "in 1 language," in build(base, tuned, ["q"], {}, ())


@pytest.mark.parametrize(
    "code", ["x</style><script>alert(1)</script><style>", "de fr", "", "EN"]
)
def test_a_language_that_is_not_a_plain_code_is_rejected(code: str) -> None:
    base, tuned = preds(code, [False], "base"), preds(code, [True], "tuned")
    with pytest.raises(ValueError, match="plain code"):
        _ = build(base, tuned, ["q"], {}, ())


def test_plain_codes_are_accepted() -> None:
    for code in ("de", "pt", "zh-TW"):
        base, tuned = preds(code, [False], "base"), preds(code, [True], "tuned")
        assert f'id="{code}"' in build(base, tuned, ["q"], {}, ())


def test_the_views_come_before_the_overview_and_the_nav_for_the_sibling_selectors() -> (
    None
):
    page = build(*fixtures(), QUESTIONS, {}, ())
    order = [
        page.index(x)
        for x in (
            '<section class="view" id="en"',
            '<section class="view" id="overview"',
            "<nav>",
        )
    ]
    assert order == sorted(order)
