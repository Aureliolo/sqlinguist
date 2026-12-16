"""The demo page, built from small fake prediction files."""

import json
import re
from typing import TYPE_CHECKING

import pytest

from sqlpilot.demo import Options, build, main, space_readme, style_only
from sqlpilot.summary import compare

if TYPE_CHECKING:
    from pathlib import Path

    from sqlpilot.summary import Prediction

QUESTIONS = [f"question {'x' * i}" for i in range(14)]
QUESTIONS[3] = "<script>" + "x" * 8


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


def unmarked(html: str) -> str:
    return html.replace("<mark>", "").replace("</mark>", "")


def test_nav_links_each_view_by_hash_and_opens_it_by_target_without_script() -> None:
    page = build(*fixtures(), QUESTIONS, {}, Options(("it",)))
    assert len(re.findall(r'<section class="view"', page)) == 3
    for name in ("overview", "en", "it"):
        assert f'<a href="#{name}">' in page
    assert '<a href="#it">Italian (machine-translated)</a>' in page
    assert '<a href="#en">English</a>' in page
    assert ".view:target { display: block; }" in page
    assert "body:has(.view:not(#overview):target) #overview" in page
    assert "body:has(#it:target) nav" in page
    assert "<script" not in page
    assert 'type="radio"' not in page


def test_header_says_what_the_page_is() -> None:
    page = build(*fixtures(), QUESTIONS, {}, Options())
    assert (
        "SQLinguist-4B is Qwen3.5-4B tuned to write SQL from questions in 2 lang"
        in page
    )
    assert (
        "<h1>SQLinguist-4B against its base, Qwen3.5-4B: examples and results</h1>"
        in page
    )
    assert "demo" not in page.lower()
    assert "Spider databases" in page


def test_overview_shows_the_accuracy_and_the_paired_change_per_language() -> None:
    base, tuned = fixtures()
    overview = view(build(base, tuned, QUESTIONS, {}, Options(("it",))), "overview")
    difference = compare(base, tuned)[0]
    low, high = difference.interval
    assert "English" in overview
    assert "Italian (machine-translated)" in overview
    assert 'class="dot gain"' in overview
    assert 'class="zero"' in overview
    assert "above zero" in overview
    assert "14.3% to 78.6%" in overview
    assert f"{100 * difference.difference:+.1f} points" in overview
    assert f"({100 * low:+.1f} to {100 * high:+.1f})" in overview


def test_examples_are_eight_wins_one_regression_and_two_failures() -> None:
    en = unmarked(view(build(*fixtures(), QUESTIONS, {}, Options()), "en"))
    assert en.count('class="ex"') == 8
    assert en.count('class="ex fail"') == 2
    assert en.count('class="ex broke"') == 1
    wins, rest = en.split('class="ex broke"', 1)
    broke, failures = rest.split('class="ex fail"', 1)
    assert "tuned sql 13" in broke
    assert "tuned broke it" in broke
    assert wins.count("tuned sql ") == 8
    assert "both wrong" in failures
    assert "tuned sql 10" in failures
    assert "tuned sql 11" in failures
    assert "tuned sql 13" not in failures


def test_sql_wraps_in_full_and_the_page_scrolls() -> None:
    page = build(*fixtures(), QUESTIONS, {}, Options())
    assert "white-space: pre-wrap" in page
    assert "text-overflow" not in page
    assert "overflow: hidden" not in page
    assert "title=" not in page
    assert "tuned sql " in unmarked(view(page, "en"))


def test_text_from_the_data_is_escaped() -> None:
    base, tuned = fixtures()
    for row in tuned:
        row["prediction"] = 'x" onmouseover="<b>'
    page = build(base, tuned, QUESTIONS, {}, Options())
    assert "<script>" not in page
    assert "&lt;script&gt;" in page
    assert "<b>" not in page.replace("<b>question", "").replace("<b>gold", "").replace(
        "<b>base", ""
    ).replace("<b>tuned", "")


def test_a_question_id_without_a_question_is_an_error() -> None:
    with pytest.raises(ValueError, match="no question"):
        _ = build(*fixtures(), QUESTIONS[:5], {}, Options())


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
    cards = view(page, "it").split('<div class="grid">')[1]
    assert "question" not in cards.replace("<b>question</b>", "")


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
    assert "@media (max-width: 900px)" in build(*fixtures(), QUESTIONS, {}, Options())


def test_the_page_says_machine_translated_not_machine_made() -> None:
    page = build(*fixtures(), QUESTIONS, {}, Options(("it",)))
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
    page = build(base, tuned, english, {"de": german}, Options())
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
    assert "in 1 language," in build(base, tuned, ["q"], {}, Options())


@pytest.mark.parametrize(
    "code", ["x</style><script>alert(1)</script><style>", "de fr", "", "EN"]
)
def test_a_language_that_is_not_a_plain_code_is_rejected(code: str) -> None:
    base, tuned = preds(code, [False], "base"), preds(code, [True], "tuned")
    with pytest.raises(ValueError, match="plain code"):
        _ = build(base, tuned, ["q"], {}, Options())


def test_plain_codes_are_accepted() -> None:
    for code in ("de", "pt", "zh-TW"):
        base, tuned = preds(code, [False], "base"), preds(code, [True], "tuned")
        assert f'id="{code}"' in build(base, tuned, ["q"], {}, Options())


def test_the_nav_and_overview_come_first_in_the_markup() -> None:
    page = build(*fixtures(), QUESTIONS, {}, Options())
    order = [
        page.index(x)
        for x in (
            "<nav>",
            '<section class="view" id="overview"',
            '<section class="view" id="en"',
        )
    ]
    assert order == sorted(order)


def sql_row(i: int, language: str, *, ok: bool, sql: str, gold: str) -> Prediction:
    return {
        "id": i,
        "language": language,
        "prediction": sql,
        "gold": gold,
        "correct": ok,
        "seconds": 1.0,
    }


def wins(
    language: str, golds: list[str], base_sql: list[str], tuned_sql: list[str]
) -> tuple[list[Prediction], list[Prediction]]:
    rows = list(enumerate(zip(golds, base_sql, tuned_sql, strict=True)))
    return (
        [sql_row(i, language, ok=False, sql=b, gold=g) for i, (g, b, _) in rows],
        [sql_row(i, language, ok=True, sql=u, gold=g) for i, (g, _, u) in rows],
    )


def questions(count: int) -> list[str]:
    return [f"ask{'x' * i}" for i in range(count)]


def shown(page: str, language: str, question: str) -> bool:
    return f"<span>{question}</span>" in view(page, language)


def test_names_and_links_come_from_the_options() -> None:
    options = Options(
        base_name="B-1", tuned_name="T<2>", model_url="https://m.example/x"
    )
    page = build(*fixtures(), QUESTIONS, {}, options)
    assert "<h1>T&lt;2&gt; against its base, B-1: examples and results</h1>" in page
    assert (
        "<title>T&lt;2&gt; against its base, B-1: examples and results</title>" in page
    )
    assert '<a href="https://m.example/x">Model</a>' in page
    assert "Code</a>" not in page


def test_the_takeaway_names_the_languages_above_zero_and_those_within_noise() -> None:
    base = [sql_row(i, "en", ok=i % 2 == 0, sql="a", gold="a") for i in range(20)]
    tuned = [sql_row(i, "en", ok=i % 2 == 1, sql="a", gold="a") for i in range(20)]
    base += [sql_row(i, "de", ok=False, sql="a", gold="a") for i in range(20)]
    tuned += [sql_row(i, "de", ok=True, sql="a", gold="a") for i in range(20)]
    page = build(base, tuned, questions(20), {}, Options())
    assert (
        "<strong>Tuning adds 100.0 points of accuracy in German."
        " The change is within noise in English.</strong>"
    ) in page
    assert 'class="change noise"' in view(page, "overview")
    assert 'class="change gain"' in view(page, "overview")


def test_a_language_below_zero_is_called_out() -> None:
    base = preds("en", [True] * 20, "base")
    tuned = preds("en", [False] * 20, "tuned")
    page = build(base, tuned, questions(20), {}, Options())
    assert "Tuning lowers accuracy in English." in page


def test_duplicate_gold_sql_and_duplicate_questions_are_shown_once() -> None:
    base, tuned = wins(
        "en",
        ["SELECT 1", "select  1", "SELECT 2", "SELECT 3"],
        ["b"] * 4,
        ["u"] * 4,
    )
    ask = ["a", "bb", "ccc", "ccc"]
    page = build(base, tuned, ask, {}, Options())
    assert page.count('class="ex"') == 2
    assert page.count("<span>ccc</span>") == 1


def test_a_glued_quote_glitch_in_either_prediction_drops_the_example() -> None:
    base, tuned = wins(
        "en",
        [f"SELECT {i}" for i in range(3)],
        ['SELECT pp"People_ID" = p"People_ID"', "b", "b"],
        ["u", 'SELECT x"Name"', "u"],
    )
    page = build(base, tuned, questions(3), {}, Options())
    assert not shown(page, "en", questions(3)[0])
    assert not shown(page, "en", questions(3)[1])
    assert shown(page, "en", questions(3)[2])


def test_each_language_view_counts_fixed_broken_and_both_wrong() -> None:
    en = view(build(*fixtures(), QUESTIONS, {}, Options()), "en")
    assert "Of 14 questions, tuning fixed 10 (tuned right, base wrong)" in en
    assert "broke 1 (base right, tuned wrong). Both wrong: 2." in en


def test_the_tag_sits_on_its_own_line_above_the_question() -> None:
    page = build(*fixtures(), QUESTIONS, {}, Options())
    assert '<div class="ex fail"><span class="tag">both wrong</span>' in page
    assert ".tag { display: block" in page


def test_words_that_differ_from_gold_are_marked_in_the_sql() -> None:
    base, tuned = wins(
        "en", ["SELECT a FROM t"], ["SELECT x FROM t"], ["SELECT a FROM t"]
    )
    en = view(build(base, tuned, ["q"], {}, Options()), "en")
    assert "<mark>x</mark>" in en
    assert "<mark>SELECT" not in en
    assert "<mark>a</mark>" not in en


def test_main_takes_names_and_links(tmp_path: Path) -> None:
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
        "--base-name",
        "Base-X",
        "--tuned-name",
        "Tuned-Y",
        "--model-url",
        "https://m.example/model",
        "--code-url",
        "https://c.example/code",
    ])
    page = (tmp_path / "out" / "index.html").read_text(encoding="utf-8")
    assert "<h1>Tuned-Y against its base, Base-X: examples and results</h1>" in page
    assert '<a href="https://m.example/model">Model</a>' in page
    assert '<a href="https://c.example/code">Code</a>' in page


def test_an_alias_prefix_or_a_bracket_does_not_make_a_token_differ_from_gold() -> None:
    base, tuned = wins(
        "en",
        ["SELECT T1.Airline FROM x AS T1 WHERE b = 1"],
        ["SELECT Airline FROM x WHERE ( b = 1 )"],
        ["SELECT c.Airline FROM x WHERE d = 1"],
    )
    en = view(build(base, tuned, ["q"], {}, Options()), "en")
    assert "<mark>Airline" not in en
    assert "<mark>c.Airline" not in en
    assert "<mark>(" not in en
    assert "<mark>)" not in en
    assert "<mark>d</mark>" in en


def test_at_most_one_card_per_database_in_a_view() -> None:
    golds = [f"SELECT {i}" for i in range(3)]
    base, tuned = wins("en", golds, ["b"] * 3, ["u"] * 3)
    page = build(
        base, tuned, questions(3), {}, Options(databases=["one", "one", "two"])
    )
    assert page.count('class="ex"') == 2
    assert shown(page, "en", questions(3)[2])


def test_the_terms_name_the_gold_and_the_question_source_of_each_language() -> None:
    langs = ("de", "pt", "it")
    base = [row for lang in langs for row in preds(lang, [False], "base")]
    tuned = [row for lang in langs for row in preds(lang, [True], "tuned")]
    page = build(base, tuned, ["q"], {}, Options(("it",)))
    assert "Gold: the reference SQL from Spider." in page
    assert "Base: Qwen3.5-4B before tuning. Tuned: SQLinguist-4B." in page
    assert " MultiSpider (human post-edited, CC BY-SA 4.0) for German." in page
    assert "Questions and gold SQL are from Spider (Yu et al., 2018)" in page
    assert "MultiSpider (Dou et al., 2023), CC BY-SA 4.0." in page
    assert (
        " spider-pt (machine translation plus manual revision) for Portuguese." in page
    )
    assert " Translated by Adaptive Data, the same service that translated" in page
    assert "not checked by people for Italian." in page


def test_the_overview_heading_row_says_how_many_questions_each() -> None:
    overview = view(build(*fixtures(), QUESTIONS, {}, Options()), "overview")
    assert "change in points (95% interval), 14 questions each" in overview


def test_the_heading_row_cells_use_the_same_narrow_layout_as_the_data_cells() -> None:
    overview = view(build(*fixtures(), QUESTIONS, {}, Options()), "overview")
    head, _, data = overview.partition('<div class="row">')
    order = {"plot", "change"}

    def classes(html: str, pattern: str) -> list[str]:
        found = re.findall(pattern, html)
        return [next((w for w in c.split() if w in order), "") for c in found]

    heads = classes(head, r'<div class="head ?([^"]*)">')
    cells = classes(data.split('<div class="row">')[0], r'<div(?: class="([^"]*)")?>')
    assert heads == cells == ["", "plot", "", "change"]


def test_the_legend_explains_blue_grey_and_red() -> None:
    legend = view(build(*fixtures(), QUESTIONS, {}, Options()), "overview")
    assert "Blue means the interval is above zero" in legend
    assert "grey that it includes zero (within noise)" in legend
    assert "red that it is below zero" in legend


def test_a_view_says_its_examples_are_a_random_sample() -> None:
    en = view(build(*fixtures(), QUESTIONS, {}, Options()), "en")
    assert "English: a random sample of what tuning fixed" in en
    assert "seeded random sample" in en


def test_brand_is_one_css_rule() -> None:
    assert build(*fixtures(), QUESTIONS, {}, Options()).count(".brand {") == 1


def test_the_takeaway_gives_a_range_and_joins_three_languages() -> None:
    base: list[Prediction] = []
    tuned: list[Prediction] = []
    for language, right in (("de", 40), ("es", 30), ("fr", 20)):
        base += [sql_row(i, language, ok=False, sql="a", gold="a") for i in range(40)]
        tuned += [
            sql_row(i, language, ok=i < right, sql="a", gold="a") for i in range(40)
        ]
    page = build(base, tuned, questions(40), {}, Options())
    assert (
        "Tuning adds 50.0 to 100.0 points of accuracy in German, Spanish and French."
        in page
    )


def split_run(fixed: int, broken: int) -> tuple[list[Prediction], list[Prediction]]:
    total = fixed + broken
    base = [
        sql_row(i, "en", ok=i >= fixed, sql="b", gold=f"g{i}") for i in range(total)
    ]
    tuned = [
        sql_row(i, "en", ok=i < fixed, sql="u", gold=f"g{i}") for i in range(total)
    ]
    return base, tuned


@pytest.mark.parametrize(
    ("fixed", "broken", "shown_fixed", "shown_broken"),
    [(20, 60, 2, 7), (90, 10, 8, 1), (100, 1, 8, 1), (1, 100, 1, 8)],
)
def test_examples_keep_the_real_ratio_of_fixed_to_broken(
    fixed: int, broken: int, shown_fixed: int, shown_broken: int
) -> None:
    base, tuned = split_run(fixed, broken)
    en = view(build(base, tuned, questions(fixed + broken), {}, Options()), "en")
    assert en.count('class="ex"') == shown_fixed
    assert en.count('class="ex broke"') == shown_broken


def test_the_sample_is_random_but_the_same_on_every_build() -> None:
    base, tuned = split_run(60, 0)
    first = build(base, tuned, questions(60), {}, Options())
    assert first == build(base, tuned, questions(60), {}, Options())
    top = sorted(q for q in questions(60) if shown(first, "en", q))
    assert top != sorted(questions(60))[:9]


def test_other_tabs_show_other_questions_when_the_sample_allows() -> None:
    base, tuned = split_run(60, 0)
    base_de = [
        sql_row(r["id"], "de", ok=r["correct"], sql="b", gold=r["gold"]) for r in base
    ]
    tuned_de = [
        sql_row(r["id"], "de", ok=r["correct"], sql="u", gold=r["gold"]) for r in tuned
    ]
    page = build(base + base_de, tuned + tuned_de, questions(60), {}, Options())
    both = [q for q in questions(60) if shown(page, "en", q) and shown(page, "de", q)]
    assert both == []


def test_other_tabs_avoid_the_same_gold_query_under_another_id() -> None:
    base, tuned = split_run(60, 0)
    for rows in (base, tuned):
        for r in rows:
            r["gold"] = f"g{r['id'] // 2}"
    base_de = [
        sql_row(r["id"], "de", ok=r["correct"], sql="b", gold=r["gold"]) for r in base
    ]
    tuned_de = [
        sql_row(r["id"], "de", ok=r["correct"], sql="u", gold=r["gold"]) for r in tuned
    ]
    page = build(base + base_de, tuned + tuned_de, questions(60), {}, Options())

    def golds(language: str) -> set[int]:
        return {i // 2 for i, q in enumerate(questions(60)) if shown(page, language, q)}

    assert golds("en")
    assert golds("en").isdisjoint(golds("de"))


def test_the_header_names_the_platform_and_links_the_dataset_and_notebook() -> None:
    options = Options(
        dataset_url="https://d.example/ds", notebook_url="https://k.example/nb"
    )
    page = build(*fixtures(), QUESTIONS, {}, options)
    assert "translated with Adaption&#x27;s Adaptive Data" in page
    assert "trained with Adaption&#x27;s AutoScientist" in page
    assert '<a href="https://d.example/ds">Training dataset</a>' in page
    assert '<a href="https://k.example/nb">Run it yourself</a>' in page


def test_the_terms_say_execution_accuracy_follows_the_gold_query() -> None:
    page = build(*fixtures(), QUESTIONS, {}, Options())
    assert "a reasonable query can count as wrong and a lucky one as right" in page


def test_machine_translated_languages_have_their_own_colour() -> None:
    overview = view(build(*fixtures(), QUESTIONS, {}, Options(("it",))), "overview")
    assert overview.count('class="dot machine"') == 1
    assert overview.count('class="dot gain"') == 1
    assert "Purple marks a language translated by machine only." in overview
    plain = view(build(*fixtures(), QUESTIONS, {}, Options()), "overview")
    assert "machine" not in plain


STYLE_WRONG = 'select "name_" from singer_ as s'
MEANING_WRONG = "SELECT age_ FROM concert_"
GOLD = "SELECT name_ FROM singer_"


def _fixes(styles: int, meanings: int) -> tuple[list[Prediction], list[Prediction]]:
    base: list[Prediction] = []
    tuned: list[Prediction] = []
    for i in range(styles + meanings):
        gold = GOLD.replace("_", str(i))
        template = STYLE_WRONG if i < styles else MEANING_WRONG
        base.append({
            "id": i, "language": "en", "prediction": template.replace("_", str(i)),
            "gold": gold, "correct": False, "seconds": 1.0,
        })  # fmt: skip
        tuned.append({
            "id": i, "language": "en", "prediction": gold, "gold": gold,
            "correct": True, "seconds": 1.0,
        })  # fmt: skip
    return base, tuned


def test_a_prefix_that_changes_the_table_is_not_a_style_difference() -> None:
    assert not style_only("SELECT T1.name FROM a AS T1", "SELECT T2.name FROM a AS T1")
    assert not style_only(
        "SELECT x FROM a JOIN b WHERE y", "SELECT x FROM a WHERE y JOIN b"
    )
    assert not style_only("SELECT count(x) FROM a", "SELECT count x FROM a")
    assert style_only('SELECT "x" FROM a AS q;', "select x from a")


def test_fixes_that_change_the_meaning_come_before_style_only_fixes() -> None:
    page = build(*_fixes(3, 3), QUESTIONS, {}, Options())
    en = view(page, "en")
    tag = '<span class="tag">style difference only</span>'
    assert en.count(tag) == 3
    assert en.rindex("age5") < en.index(tag)
    assert 'class="ex style"' in en


def test_a_style_only_fix_fills_the_sample_only_after_the_meaning_fixes() -> None:
    en = view(build(*_fixes(5, 1), QUESTIONS, {}, Options()), "en")
    assert en.count('class="ex') == 6
    assert en.index("age5") < en.index('<span class="tag">style difference only')


def test_the_space_readme_names_the_page_and_its_licence() -> None:
    base, tuned = fixtures()
    text = space_readme(Options(("it",)), compare(base, tuned))
    head = ["---", "title: SQLinguist-4B examples", "colorFrom: blue"]
    assert text.startswith("\n".join([*head, "colorTo: gray", "sdk: static", ""]))
    assert (
        "short_description: Questions in 2 languages, the SQL two models wrote" in text
    )
    assert "# SQLinguist-4B examples" in text
    assert "No model runs on this page." in text
    assert "Spider (Yu et al., 2018) and MultiSpider (Dou et al., 2023)" in text
    assert "both CC BY-SA 4.0" in text
    assert "Spider dev questions in 2 languages" in text


def test_a_legend_says_what_the_highlight_marks() -> None:
    en = view(build(*fixtures(), QUESTIONS, {}, Options()), "en")
    assert "where a query differs from gold" in en
    assert "style difference only" in en
    assert "wrong in meaning come first" in en


def test_the_tabs_wrap_instead_of_scrolling() -> None:
    page = build(*fixtures(), QUESTIONS, {}, Options())
    assert "flex-wrap: wrap" in page
    assert "overflow-x" not in page


def test_the_overview_has_labelled_axis_ticks() -> None:
    overview = view(build(*fixtures(), QUESTIONS, {}, Options()), "overview")
    ticks = re.findall(
        r'<i class="tick" style="left:[\d.]+%"><span>([+-]\d+)</span>', overview
    )
    assert len(ticks) >= 3
    assert "+0" in ticks
