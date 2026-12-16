"""The BIRD dev comparison: its order, its sentence and the submission title."""

import pytest

from sqlpilot.birdtable import (
    CAPTION,
    PUBLISHED,
    gap_to_gpt4o,
    lead,
    ranking,
    table,
    title,
)


def test_the_rows_are_sorted_by_score_with_ours_among_them() -> None:
    scores = [e.score for e in ranking(50.4, 60.2)]
    assert scores == sorted(scores, reverse=True)
    names = [e.model for e in ranking(50.4, 60.2)]
    assert names.index("SQLinguist-4B") == names.index("GPT-4o") + 1
    assert names.index("Qwen3.5-4B (our base)") > names.index(
        "Qwen2.5-Coder-7B-Instruct"
    )


def test_a_better_score_moves_our_row_up() -> None:
    names = [e.model for e in ranking(50.4, 64.5)]
    assert names[0] == "SQLinguist-4B"


def test_the_table_bolds_our_row_and_ends_with_the_caption() -> None:
    lines = table(50.4, 60.2)
    assert "| **SQLinguist-4B** | **4B** | **60.2%** | **our harness** |" in lines
    assert "| Qwen3.5-4B (our base) | 4B | 50.4% | our harness |" in lines
    assert lines[-1] == CAPTION
    assert len(lines) == len(PUBLISHED) + 2 + 2 + 2


def test_every_published_row_has_a_source_link() -> None:
    assert all(e.url.startswith("https://") for e in PUBLISHED)


def test_the_lead_sentence_is_worked_out_from_the_score() -> None:
    assert lead(60.2) == (
        "**At 4B, SQLinguist-4B scores 60.2% on BIRD dev: ahead of GPT-4o-mini and"
        " Qwen2.5-Coder-7B, and within 1.7 points of GPT-4o.**"
    )


def test_a_score_far_below_gpt4o_says_how_far_behind() -> None:
    assert "points behind GPT-4o" in lead(58.9)
    assert "within" not in lead(58.9)


def test_a_score_above_gpt4o_puts_it_among_the_names_passed() -> None:
    assert "ahead of GPT-4o, GPT-4o-mini and " in lead(62.5)


def test_a_tie_with_gpt4o_is_level_not_ahead() -> None:
    for tuned in (61.9, round(100 * 949 / 1534, 1)):
        text = lead(tuned)
        assert "level with GPT-4o" in text
        assert "ahead of GPT-4o," not in text
        assert "ahead of GPT-4o-mini" in text


@pytest.mark.parametrize(
    ("tuned", "near"), [(60.2, True), (60.0, True), (59.8, False), (62.0, True)]
)
def test_the_title_names_gpt4o_only_when_the_gap_is_under_two_points(
    tuned: float, *, near: bool
) -> None:
    assert (" near GPT-4o on BIRD" in title(tuned)) is near
    assert title(tuned).startswith("SQLinguist-4B: a 4B text-to-SQL model")
    assert title(tuned).endswith(", in 10 languages")


def test_the_gap_is_rounded_to_a_tenth() -> None:
    assert gap_to_gpt4o(60.2) == pytest.approx(1.7)
