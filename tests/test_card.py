"""The model card: front matter, tables, training keys, usage, contamination line."""

import json
import re
import sqlite3
import subprocess  # ruff: ignore[suspicious-subprocess-import]
import sys
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

import pytest

from sqlpilot.card import CardOptions, ablation_reading, build_card, main, provenance
from sqlpilot.pilot import SYSTEM_PROMPT, SYSTEM_PROMPTS, build_prompt, schema_of
from sqlpilot.summary import Difference

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from sqlpilot.summary import Prediction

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


def _predictions(
    path: Path, every: int, languages: Sequence[str] = ("en", "de", "it")
) -> Path:
    rows = [
        {
            "id": i,
            "language": language,
            "prediction": "",
            "gold": "",
            "correct": i % every == 0,
            "seconds": 1.0,
        }
        for language in languages
        for i in range(20)
    ]
    _ = path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _run(  # ruff: ignore[too-many-parameters] - one argument per card input
    tmp_path: Path,
    training: dict[str, object],
    train_dbs: Sequence[str] | None = ("train_db",),
    *extra: str,
    dataset: str = "someone/data",
    licence: str = "apache-2.0",
    languages: Sequence[str] = ("en", "de", "it"),
) -> str:
    dev = tmp_path / "dev.json"
    _ = dev.write_text(
        json.dumps([{"sql": EASY, "db_id": "dev_db"}] * 20), encoding="utf-8"
    )
    if train_dbs is not None:
        rows = tmp_path / "rows.jsonl"
        _ = rows.write_text(
            "".join(
                json.dumps({"db_id": db, "language": "de" if i % 2 else "en"}) + "\n"
                for i, db in enumerate(train_dbs)
            ),
            encoding="utf-8",
        )
        training = {**training, "train_file": rows.name}
    info = tmp_path / "training.json"
    _ = info.write_text(json.dumps(training), encoding="utf-8")
    out = tmp_path / "card"
    main([
        str(_predictions(tmp_path / "base.jsonl", 4, languages)),
        str(_predictions(tmp_path / "tuned.jsonl", 2, languages)),
        "--dev-json",
        str(dev),
        "--training",
        str(info),
        "--hf-dataset",
        dataset,
        "--model-id",
        "someone/model",
        "--license",
        licence,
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
    assert 'license: "apache-2.0"' in head
    assert '- "someone/data"' in head
    assert "library_name: transformers" in head
    assert "lora" not in head
    assert "pipeline_tag: text-generation" in head
    assert "- adaption" not in head
    assert "- autoscientist" not in head
    assert '- "en"\n- "de"\n- "it"\n' in head
    assert "value: 50.0" in head
    adapter = _run(tmp_path, {}, ("train_db",), "--adapter").split("---")[1]
    assert "library_name: peft" in adapter
    assert "- lora" in adapter


def test_machine_made_results_sit_below_the_public_ones(tmp_path: Path) -> None:
    card = _run(tmp_path, {})
    assert "greedy" in card
    assert "| German (de) | 20 | 25.0% (5) | 50.0% (10) | +25.0 | [" in card
    machine = card.index("### Machine-translated test sets")
    assert card.index("| German (de) | 20") < machine < card.index("| Italian (it) |")
    assert "| German (de) | easy | 20 |" in card
    assert card.index("#### Machine-translated test sets") > card.index("| easy |")


def test_training_prints_only_the_keys_given(tmp_path: Path) -> None:
    card = _run(tmp_path, {"rank": 16, "platform": "Kaggle", "unknown": "x"})
    assert "- LoRA rank: 16" in card
    assert "- Platform: Kaggle" in card
    assert "Epochs" not in card
    assert "unknown" not in card
    assert "## Training\n" not in _run(tmp_path, {})


def test_usage_carries_the_pilot_prompt_text(tmp_path: Path) -> None:
    card = _run(tmp_path, {})
    assert SYSTEM_PROMPT in card
    assert build_prompt("{schema}", "{question}") in card.replace("\\n", "\n")
    assert "The system text is the system turn" in card
    assert '{"role": "system", "content": SYSTEM_PROMPT}' in card
    assert 'AutoTokenizer.from_pretrained("someone/model")' in card
    single = _run(tmp_path, {}, ("train_db",), "--single-turn")
    assert "inside the user turn" in single
    assert '{"role": "system"' not in single
    assert '"someone/model", dtype=torch.float16' in card
    assert "THIS_REPOSITORY" not in card
    assert "PeftModel" not in card
    adapter = _run(tmp_path, {}, ("train_db",), "--adapter")
    assert 'PeftModel.from_pretrained(model, "someone/model")' in adapter
    assert 'AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")' in adapter


def test_the_card_says_when_base_and_tuned_were_prompted_differently(
    tmp_path: Path,
) -> None:
    assert "prompted in a different format" not in _run(tmp_path, {})
    assert "prompted in a different format" not in _run(
        tmp_path, {}, ("train_db",), "--single-turn", "--base-single-turn"
    )
    assert "prompted in a different format" in _run(
        tmp_path, {}, ("train_db",), "--single-turn"
    )


def _snippet_schema_of(card: str) -> Callable[[str], str]:
    code = re.search(r"````python\n(.*?)\n````", card, re.DOTALL)
    assert code
    names: dict[str, Any] = {"sqlite3": sqlite3}
    start = code[1].index("def ")
    stop = code[1].index("\n\n\ntokenizer =")
    exec(code[1][start:stop], names)  # ruff: ignore[exec] - runs the card's own snippet
    return cast("Callable[[str], str]", names["schema_of"])


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_the_card_snippet_builds_the_schema_the_pilot_scores(
    tmp_path: Path, version: str
) -> None:
    db = tmp_path / "a.sqlite"
    connection = sqlite3.connect(db)
    _ = connection.execute('CREATE TABLE singer (id INTEGER, "full name" TEXT, n TEXT)')
    _ = connection.execute(
        "INSERT INTO singer VALUES (1, 'Ann  B', NULL), (2, 'Bo', NULL)"
    )
    connection.commit()
    connection.close()
    card = _run(tmp_path, {}, ("train_db",), "--prompt-version", version)
    assert SYSTEM_PROMPTS[version] in card
    assert _snippet_schema_of(card)(str(db)) == schema_of(db, version)


def test_the_reproduce_commands_always_name_the_prompt_version(
    tmp_path: Path,
) -> None:
    v1 = _run(tmp_path, {}, ("train_db",), "--prompt-version", "v1")
    assert v1.split("## Reproduce")[1].count("--prompt-version v1") >= 2
    v2 = _run(tmp_path, {}).split("## Reproduce")[1]
    assert v2.count("--prompt-version v2") >= 2
    assert "--prompt-version v1" not in v2


@pytest.mark.parametrize("extra", [(), ("--adapter",), ("--single-turn",)])
def test_the_usage_snippet_compiles(tmp_path: Path, extra: tuple[str, ...]) -> None:
    card = _run(tmp_path, {}, ("train_db",), *extra)
    code = re.search(r"````python\n(.*?)\n````", card, re.DOTALL)
    assert code
    _ = compile(code[1], "snippet", "exec")


def test_the_card_states_that_no_database_is_shared(tmp_path: Path) -> None:
    card = _run(tmp_path, {})
    assert "appears in the training rows" in card
    assert "Spider only, with SQLite databases only" in card
    assert "may be in the base model's pretraining" in card


def test_the_card_names_the_model_and_where_each_test_set_came_from(
    tmp_path: Path,
) -> None:
    card = _run(tmp_path, {})
    assert "# SQLinguist-4B:" in card
    assert "- name: SQLinguist-4B" in card
    assert "the with_English_value variant" in card
    assert "English (en) is MultiSpider's dev_en, identical to Spider dev." in card
    assert "German (de) comes from MultiSpider (Dou et al., 2023)" in card
    assert "Italian (it) is our own machine translation of Spider dev" in card
    assert "translated by the same service, Adaption's Adaptive Data" in card
    assert "MultiSpider and spider-pt sets are the stronger evidence" in card
    assert "(Yu et al., 2018)" in card
    head = card.split("---")[1]
    assert "name: Spider dev de\n      type: dreamerdeo/multispider" in head
    assert (
        'name: Spider dev it (machine-translated)\n      type: "someone/data"' in head
    )
    assert "config: dev_it" in head
    assert "spider-dev-" not in head


def test_test_set_verbs_and_names_follow_the_number_of_languages() -> None:
    one = " ".join(provenance(["de", "it"], ("it",)))
    assert "German (de) comes from" in one
    assert "Italian (it) is our own" in one
    many = " ".join(provenance(["de", "fr", "it", "hi"], ("it", "hi")))
    assert "German (de) and French (fr) come from" in many
    assert "Italian (it) and Hindi (hi, Devanagari) are our own" in many
    assert "(Devanagari) (hi)" not in many


def test_the_train_file_is_read_from_the_training_json_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    assert "appears in the training rows" in _run(tmp_path, {})


@pytest.mark.parametrize(
    ("dataset", "licence"),
    [
        ("x: y #z", "mit"),
        ("someone/data", "a b"),
        ("-", "mit"),
        ("someone/data", "-"),
    ],
)
def test_front_matter_ids_that_are_not_plain_are_refused(
    tmp_path: Path, dataset: str, licence: str
) -> None:
    with pytest.raises(ValueError, match="front matter id"):
        _ = _run(tmp_path, {}, dataset=dataset, licence=licence)


def test_the_machine_languages_are_joined_with_and_and_pluralised(
    tmp_path: Path,
) -> None:
    card = _run(
        tmp_path,
        {},
        ("train_db",),
        "--machine-made",
        "it,hi",
        languages=("en", "it", "hi"),
    )
    assert "The test sets for Italian (it) and Hindi (hi) are" in card
    assert card.count("Devanagari") == 1
    assert "are our own machine translations of Spider dev" in card


@pytest.mark.parametrize("value", ["0x1F", "0b101", "2023-01-01", "null", "1.0"])
def test_front_matter_ids_are_quoted_so_yaml_keeps_them_text(
    tmp_path: Path, value: str
) -> None:
    card = _run(tmp_path, {}, dataset=value, licence=value)
    head = card.split("---")[1]
    assert f'license: "{value}"' in head
    assert f'- "{value}"' in head
    assert f'type: "{value}"' in head


def test_language_codes_are_quoted_so_norwegian_is_not_a_boolean(
    tmp_path: Path,
) -> None:
    card = _run(
        tmp_path, {}, ("train_db",), "--machine-made", "no", languages=("en", "no")
    )
    assert '- "no"' in card.split("---")[1]


def _options() -> CardOptions:
    return CardOptions(("it",), "someone/data", "mit", "someone/model", "disjoint")


def _answers(languages: dict[str, range], correct_every: int) -> list[Prediction]:
    return [
        {
            "id": i,
            "language": language,
            "prediction": "",
            "gold": "",
            "correct": i % correct_every == 0,
            "seconds": 1.0,
        }
        for language, ids in languages.items()
        for i in ids
    ]


def test_languages_with_different_question_ids_are_refused() -> None:
    ids = {"en": range(20), "de": range(10), "fr": range(5)}
    with pytest.raises(ValueError, match="different questions: de, fr"):
        _ = build_card(
            _answers(ids, 4), _answers(ids, 2), ["easy"] * 20, {}, _options()
        )


def test_hardness_rows_follow_the_level_order_and_skip_a_missing_level() -> None:
    ids = {"en": range(20), "de": range(20)}
    labels = ["extra", "medium"] * 10
    card = build_card(_answers(ids, 4), _answers(ids, 2), labels, {}, _options())
    rows = [x for x in card.splitlines() if x.startswith("| English (en) |")]
    assert [x.split(" | ")[1] for x in rows[1:]] == ["medium", "extra"]
    assert "| hard |" not in card


def test_a_language_with_no_known_source_is_refused() -> None:
    ids = {"en": range(20), "hi": range(20)}
    with pytest.raises(ValueError, match="no known source for languages: hi"):
        _ = build_card(
            _answers(ids, 4), _answers(ids, 2), ["easy"] * 20, {}, _options()
        )


def test_every_interval_cell_is_a_signed_pair() -> None:
    ids = {"en": range(20)}
    card = build_card(_answers(ids, 4), _answers(ids, 2), ["easy"] * 20, {}, _options())
    cells = re.findall(r"\| (\[[^|]*\]) \|", card)
    assert len(cells) == 4
    assert all(re.fullmatch(r"\[[+-]\d+\.\d, [+-]\d+\.\d\]", c) for c in cells)


def test_the_card_writer_needs_no_charts_install_until_it_draws() -> None:
    code = "import sys; sys.modules['matplotlib'] = None; import sqlpilot.card"
    _ = subprocess.run([sys.executable, "-I", "-c", code], check=True)  # ruff: ignore[subprocess-without-shell-equals-true]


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


def _pair(
    languages: dict[str, tuple[int, int]],
) -> tuple[list[Prediction], list[Prediction]]:
    def side(index: int) -> list[Prediction]:
        return [
            p
            for x, every in languages.items()
            for p in _answers({x: range(100)}, every[index])
        ]

    return side(0), side(1)


def _card(
    languages: dict[str, tuple[int, int]], options: CardOptions | None = None
) -> str:
    base, tuned = _pair(languages)
    return build_card(base, tuned, ["easy"] * 100, {}, options or _options())


def test_the_lead_sentence_names_gains_losses_and_noise_from_the_intervals() -> None:
    card = _card({"en": (4, 2), "de": (3, 3), "fr": (2, 4), "es": (2, 2)})
    assert (
        "Tuning gains 25.0 points in English (en), with an interval above zero." in card
    )
    assert (
        "Tuning loses 25.0 points in French (fr), with an interval below zero." in card
    )
    noise = (
        "The changes in German (de) and Spanish (es) are within noise, since their"
        " intervals include zero."
    )
    assert noise in card
    one = _card({"en": (4, 2), "de": (3, 3)})
    assert (
        "The change in German (de) is within noise, since its interval includes zero."
        in one
    )
    assert "loses" not in one


def test_the_lead_sentence_gives_the_range_when_gains_differ() -> None:
    card = _card({"en": (4, 2), "de": (4, 1)})
    assert (
        "gains 25.0 to 75.0 points in English (en) and German (de), with intervals"
        in card
    )


def test_each_row_shows_correct_counts_and_the_questions_only_one_model_got_right() -> (
    None
):
    card = _card({"en": (4, 2)})
    assert "Only Qwen3.5-4B right | Only SQLinguist-4B right" in card
    assert "| English (en) | 100 | 25.0% (25) | 50.0% (50) | +25.0 | [" in card
    row = next(x for x in card.splitlines() if x.startswith("| English (en) | 100 |"))
    assert row.endswith("| 0 | 25 |")


def test_hardness_sits_in_a_details_block_with_pooled_rows_and_a_caption() -> None:
    card = _card({"en": (4, 2), "de": (3, 3)})
    block = card[card.index("<details>") : card.index("</details>")]
    assert "| All human-checked languages | easy | 200 |" in block
    assert "| English (en) | easy | 100 |" in block
    assert (
        "Whiskers: paired 95% interval of the change. Only en easy sits above zero."
        in card
    )
    flat = _card({"en": (2, 2)})
    assert "No bar sits above zero." in flat
    many = _card({"en": (4, 2), "de": (4, 2)})
    assert "Only en easy and de easy sit above zero." in many


def test_other_models_are_compared_on_their_shared_questions_with_sizes() -> None:
    base, tuned = _pair({"en": (4, 2)})
    seven = _answers({"en": range(40)}, 5)
    four = _answers({"en": range(100)}, 3)
    options = CardOptions(
        ("it",),
        "someone/data",
        "mit",
        "someone/model",
        "disjoint",
        others=(("OmniSQL-7B", seven), ("Qwen3.5-4B, system turn", four)),
    )
    card = build_card(base, tuned, ["easy"] * 100, {}, options)
    assert "### Compared with other models" in card
    assert "| OmniSQL-7B | English (en) | 40 | 20.0% (8) |" in card
    assert "| Qwen3.5-4B, system turn | English (en) | 100 | 34.0% (34) |" in card
    assert "OmniSQL-7B (7B) is larger than SQLinguist-4B (4B)." in card
    assert "Qwen3.5-4B (" not in card
    assert "Compared with other models" not in _card({"en": (4, 2)})


def _versus_card(others: list[Prediction], base_every: int = 2) -> str:
    base, tuned = _pair({"en": (4, base_every)})
    options = CardOptions(
        ("it",),
        "someone/data",
        "mit",
        "someone/model",
        "disjoint",
        others=(("OmniSQL-7B", others),),
    )
    return build_card(base, tuned, ["easy"] * 100, {}, options)


def test_the_comparison_sentence_sits_after_the_results_and_follows_the_intervals() -> (
    None
):
    slow = _answers({"en": range(100)}, 2)
    for p in slow:
        p["seconds"] = 4.0
    card = _versus_card(slow)
    sentence = (
        "On English, SQLinguist-4B (4B) is level with OmniSQL-7B (7B), within noise"
        " (+0.0 points), and answers about 4 times faster."
    )
    assert sentence in card
    assert card.index("(accuracy.png)") < card.index(sentence)
    assert card.index(sentence) < card.index("### Compared with other models")
    assert "On English" not in _card({"en": (4, 2)})


def test_the_comparison_sentence_claims_a_lead_only_with_an_interval_above_zero() -> (
    None
):
    weak = _answers({"en": range(100)}, 20)
    assert "is ahead of OmniSQL-7B (7B) (+" in _versus_card(weak)
    strong = _answers({"en": range(100)}, 1)
    assert "is behind OmniSQL-7B (7B) (" in _versus_card(strong, 20)


def test_the_comparison_range_is_ordered_by_value_and_a_mixed_verdict_reads_whole() -> (
    None
):
    base, tuned = _pair({"en": (4, 2), "de": (2, 4)})
    other = _answers({"en": range(100)}, 20) + _answers({"de": range(100)}, 1)
    options = CardOptions(
        ("it",),
        "someone/data",
        "mit",
        "someone/model",
        "disjoint",
        others=(("OmniSQL-7B", other),),
    )
    card = build_card(base, tuned, ["easy"] * 100, {}, options)
    assert (
        "is ahead of OmniSQL-7B (7B) in English, and behind OmniSQL-7B (7B) in German"
        in card
    )
    match = re.search(r"\(([+-][\d.]+) to ([+-][\d.]+) points\)", card)
    assert match
    assert float(match[1]) < float(match[2])


def test_a_lower_case_size_in_a_label_gets_the_larger_than_sentence(
    tmp_path: Path,
) -> None:
    other = _predictions(tmp_path / "other.jsonl", 5)
    card = _run(tmp_path, {}, ("train_db",), "--other", f"sqlcoder-7b-2={other}")
    assert "sqlcoder-7b-2 (7B) is larger than SQLinguist-4B (4B)." in card


def test_the_snippet_reads_any_fence_tag_and_crlf_schemas() -> None:
    card = _card({"en": (4, 2)})
    snippet = card[card.index("````python") :]
    pattern = re.search(r'findall\(r"(.*?)", answer', snippet)
    assert pattern
    regex = pattern[1]
    for answer in ("```SQL\nSELECT 1```", "```\r\nSELECT 1```", "```\nSELECT 1```"):
        assert re.findall(regex, answer, re.DOTALL) == ["SELECT 1"]
    assert '.replace("\\r\\n", "\\n")' in snippet


def test_pooled_hardness_rows_leave_out_machine_made_languages() -> None:
    card = _card({"en": (4, 2), "it": (4, 2)})
    block = card[card.index("<details>") : card.index("</details>")]
    assert "| All human-checked languages | easy | 100 |" in block
    assert "All languages" not in block


def test_the_other_option_reads_label_and_path(tmp_path: Path) -> None:
    other = _predictions(tmp_path / "other.jsonl", 5)
    card = _run(tmp_path, {}, ("train_db",), "--other", f"Big-9B={other}")
    assert "| Big-9B | English (en) | 20 |" in card
    assert "Big-9B (9B) is larger than SQLinguist-4B (4B)." in card
    with pytest.raises(SystemExit):
        _ = _run(tmp_path, {}, ("train_db",), "--other", "no-path")


def test_training_data_facts_come_from_the_rows_and_the_training_json(
    tmp_path: Path,
) -> None:
    card = _run(
        tmp_path,
        {"source": "Spider train questions, machine-translated."},
        ("a", "b", "c"),
    )
    assert "## Training data" in card
    assert "trained on 3 rows from 3 Spider train databases." in card
    assert "| English (en) | 2 |" in card
    assert "| German (de) | 1 |" in card
    assert "Rows per language" in card
    assert "Source: Spider train questions, machine-translated." in card
    assert "[someone/data](https://huggingface.co/datasets/someone/data)" in card
    assert "the gains are in-domain" in card
    assert "Source:" not in _run(tmp_path, {})


def test_training_values_are_formatted_for_reading(tmp_path: Path) -> None:
    card = _run(
        tmp_path,
        {
            "learning_rate": 1e-05,
            "rows": 24915,
            "target_modules": ["q_proj", "k_proj"],
            "steps": 252,
            "batch_size": 8,
            "max_length": 2048,
            "hardware": "one GPU",
            "selection": "eval loss on a held-out split",
        },
    )
    assert "- Learning rate: 1e-5\n" in card
    assert "- Training rows: 24,915\n" in card
    assert "- LoRA target modules: q_proj, k_proj\n" in card
    assert "- Steps: 252\n" in card
    assert "- Batch size: 8\n" in card
    assert "- Maximum sequence length: 2,048\n" in card
    assert "- Hardware: one GPU\n" in card
    assert "- Iteration chosen by: eval loss on a held-out split\n" in card
    assert "Iteration chosen by" not in _run(tmp_path, {})


def test_links_appear_only_when_given_and_the_scorer_links_to_the_code(
    tmp_path: Path,
) -> None:
    plain = _run(tmp_path, {})
    assert "- Code:" not in plain
    assert "- Demo:" not in plain
    assert "- Notebook:" not in plain
    assert "[execacc.py]" not in plain
    card = _run(
        tmp_path,
        {},
        ("train_db",),
        "--code-url",
        "https://example.org/code/",
        "--demo-url",
        "https://example.org/demo",
        "--notebook-url",
        "https://example.org/nb",
    )
    assert "- Code: https://example.org/code/\n" in card
    assert "- Demo: https://example.org/demo\n" in card
    assert "- Notebook: https://example.org/nb\n" in card
    assert (
        "[execacc.py](https://example.org/code/blob/main/src/sqlpilot/execacc.py)"
        in card
    )
    only = _run(tmp_path, {}, ("train_db",), "--demo-url", "https://example.org/demo")
    assert "- Demo:" in only
    assert "- Code:" not in only


def test_the_scoring_text_names_the_metric_precisely() -> None:
    card = _card({"en": (4, 2)})
    assert "execution accuracy (EX): the share of questions where" in card
    assert card.count("(EX)") == 1
    assert "on the original Spider database" in card
    assert "They are not test-suite accuracy, which also runs every query" in card
    assert "last fenced SQL block, cut at its first statement" in card
    assert "batched FP16 greedy" in card


def test_reproduce_commands_follow_the_options_and_bibtex_is_given(
    tmp_path: Path,
) -> None:
    card = _run(
        tmp_path,
        {},
        ("train_db",),
        "--single-turn",
        "--adapter-subfolder",
        "adapter",
    )
    assert "## Reproduce" in card
    repro = card.split("## Reproduce")[1]
    assert (
        "push --user YOUR_KAGGLE_USER --slug sqlpilot-base"
        " --dataset YOUR_KAGGLE_USER/ours --extra it=/kaggle/input/ours/dev_it.jsonl"
        " --prompt-version v2\n"
    ) in repro
    assert (
        "push --user YOUR_KAGGLE_USER --slug sqlpilot-tuned"
        " --dataset YOUR_KAGGLE_USER/tuned --dataset YOUR_KAGGLE_USER/ours"
        " --model /kaggle/input/tuned/adapter --single-turn"
        " --extra it=/kaggle/input/ours/dev_it.jsonl --prompt-version v2\n"
    ) in repro
    assert "--slug sqlpilot-base --out out\n" in repro
    assert "--slug sqlpilot-tuned --out out\n" in repro
    assert (
        "--compare out/predictions-base.jsonl out/predictions-adapter.jsonl"
        " --by-hardness dev_en.json\n"
    ) in repro
    assert "YOU/" not in repro
    plain = _run(tmp_path, {}).split("## Reproduce")[1]
    assert "--model /kaggle/input/tuned --extra" in plain or "ours" not in plain
    assert "predictions-tuned.jsonl" in plain
    assert "--single-turn" not in plain
    assert "@inproceedings{yu-etal-2018-spider," in card
    assert 'doi = "10.18653/v1/D18-1425"' in card
    assert "@inproceedings{dou2023multispider," in card
    assert "doi = {10.1609/aaai.v37i11.26499}" in card


def test_the_adapter_only_snippet_loads_from_the_subfolder(tmp_path: Path) -> None:
    card = _run(tmp_path, {}, ("train_db",), "--adapter-subfolder", "adapter")
    assert "### LoRA adapter only" in card
    assert 'PeftModel.from_pretrained(model, "someone/model",' in card
    assert "AutoModelForImageTextToText.from_pretrained(" in card
    adapter = card.split("### LoRA adapter only")[1]
    assert "AutoModelForCausalLM" not in adapter.split("```python")[1]
    assert "so it loads with AutoModelForCausalLM" in adapter
    assert 'subfolder="adapter"' in card
    assert "### LoRA adapter only" not in _run(tmp_path, {})
    code = re.search(r"```python\nfrom peft.*?\n```", card, re.DOTALL)
    assert code
    _ = compile(code[0].split("\n", 1)[1].rsplit("\n", 1)[0], "adapter", "exec")


def test_requirements_come_from_the_training_json(tmp_path: Path) -> None:
    card = _run(tmp_path, {"requirements": "transformers >= 5.1, torch with CUDA"})
    assert "Requirements: transformers >= 5.1, torch with CUDA\n" in card
    assert "Requirements:" not in _run(tmp_path, {})


def test_the_usage_shows_the_schema_format_the_answer_extraction_and_the_hint(
    tmp_path: Path,
) -> None:
    card = _run(tmp_path, {})
    assert "FROM sqlite_master" in card
    assert (
        "Pass the raw CREATE TABLE statements of your database, as the eval did."
        in card
    )
    assert "Training and scoring always used 'Hint: None'. Hints are untested." in card
    assert "nearly always answers with one query in a sql code block" in card
    assert "Take the last block." in card
    assert "blocks[-1]" in card
    assert "## Intended use" in card
    assert "read-only access" in card


def test_the_opening_sentence_names_a_fine_tuned_model_or_an_adapter(
    tmp_path: Path,
) -> None:
    card = _run(tmp_path, {})
    assert "Qwen/Qwen3.5-4B fine-tuned to write SQLite queries" in card
    assert "in 3 languages." in card
    assert "A model for" not in card
    adapter = _run(tmp_path, {}, ("train_db",), "--adapter")
    assert "A LoRA adapter for Qwen/Qwen3.5-4B that writes SQLite queries" in adapter


def test_model_index_names_the_config_and_split_of_multispider(tmp_path: Path) -> None:
    head = _run(tmp_path, {}).split("---")[1]
    expected = (
        "type: dreamerdeo/multispider\n      "
        "config: with_English_value\n      split: dev"
    )
    assert expected in head


def test_the_licence_section_names_the_weights_and_the_data_licence(
    tmp_path: Path,
) -> None:
    dataset = tmp_path / "dataset.md"
    _ = dataset.write_text(
        "---\nlicense: cc-by-sa-4.0\ntags:\n- x\n---\n# Data\n", encoding="utf-8"
    )
    card = _run(tmp_path, {}, ("train_db",), "--dataset-card", str(dataset))
    assert "## Licence\n\nWeights: Apache-2.0, kept from Qwen3.5-4B.\n" in card
    assert (
        "Training data: released separately under cc-by-sa-4.0, as stated on the card"
        " of someone/data. The Spider questions it comes from are CC BY-SA 4.0."
    ) in card
    assert "Training data:" not in _run(tmp_path, {}).split("## Licence")[1]
    for text in ("---\ntags:\n- x\n---\n", "# Data\n", "# T\n---\nlicense: mit\n---\n"):
        _ = dataset.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match="no license"):
            _ = _run(tmp_path, {}, ("train_db",), "--dataset-card", str(dataset))


def test_the_first_chart_is_the_change_with_the_paired_interval() -> None:
    card = _card({"en": (4, 2)})
    assert "![Change in execution accuracy per language, tuned minus base" in card
    assert "Whiskers: the paired 95% interval of the change, the same numbers" in card
    assert "bootstrap interval of each model's accuracy" not in card


def test_the_pooled_row_leads_the_table_and_the_summary() -> None:
    card = _card({"en": (4, 2), "de": (3, 3), "it": (4, 2)})
    assert card.index(
        "Across all human-checked languages pooled, tuning gains 12.5"
    ) < (card.index("Tuning gains"))
    row = next(x for x in card.splitlines() if x.startswith("| All human-checked"))
    assert row.startswith("| All human-checked languages | 200 | 29.5% (59) |")
    assert "Italian" not in row
    assert card.index(row) < card.index("| English (en) | 100 |")
    assert "resampling whole questions across languages" in card
    assert "not adjusted for testing 3 languages" in card


def test_the_tables_name_the_models() -> None:
    card = _card({"en": (4, 2)})
    assert "| Language | Questions | Qwen3.5-4B | SQLinguist-4B | Change" in card
    assert "| Language | Hardness | Questions | Qwen3.5-4B | SQLinguist-4B |" in card
    assert "| Base |" not in card
    assert "| Tuned |" not in card


def test_the_card_says_both_models_got_the_same_prompt_only_when_they_did() -> None:
    assert "Both models got the same prompt." in _card({"en": (4, 2)})
    differs = CardOptions(
        ("it",), "someone/data", "mit", "someone/model", "disjoint", single_turn=True
    )
    assert "Both models got the same prompt." not in _card({"en": (4, 2)}, differs)


def test_the_questions_both_models_answered_appears_only_when_the_counts_differ() -> (
    None
):
    base, tuned = _pair({"en": (4, 2)})
    assert "both models answered" not in build_card(
        base, tuned, ["easy"] * 100, {}, _options()
    )
    card = build_card(base, tuned[:60], ["easy"] * 100, {}, _options())
    assert "over the questions both models answered." in card


@pytest.mark.parametrize(
    ("single", "where"),
    [(False, "inside the user turn"), (True, "in its own turn")],
)
def test_the_format_check_states_the_largest_move_and_how_many_are_significant(
    *, single: bool, where: str
) -> None:
    ids = {"en": range(100), "de": range(100)}
    other = _answers(ids, 4)
    other[0]["correct"] = not other[0]["correct"]
    base, tuned = _pair({"en": (4, 2), "de": (4, 2)})
    options = CardOptions(
        ("it",),
        "someone/data",
        "mit",
        "someone/model",
        "disjoint",
        base_single_turn=single,
        single_turn=single,
        format_check=other,
    )
    card = build_card(base, tuned, ["easy"] * 100, {}, options)
    assert (
        f"Scored with the system text {where} instead, the base model moves by at"
        " most 1.0 points in any language, and in none significantly."
    ) in card
    assert "format_check" not in _card({"en": (4, 2)})
    big = _answers(ids, 2)
    options = CardOptions(
        ("it",), "someone/data", "mit", "someone/model", "disjoint", format_check=big
    )
    card = build_card(base, tuned, ["easy"] * 100, {}, options)
    assert (
        "by at most 25.0 points in any language, and in 2 languages significantly"
        in card
    )


def test_the_format_check_option_reads_a_predictions_file(tmp_path: Path) -> None:
    other = _predictions(tmp_path / "other.jsonl", 3)
    card = _run(tmp_path, {}, ("train_db",), "--format-check", str(other))
    assert "the base model moves by at most" in card


def test_the_other_models_table_links_the_hub_model_and_gives_seconds() -> None:
    base, tuned = _pair({"en": (4, 2)})
    seven = _answers({"en": range(40)}, 5)
    for p in seven:
        p["seconds"] = 2.5
    options = CardOptions(
        ("it",),
        "someone/data",
        "mit",
        "someone/model",
        "disjoint",
        others=(("OmniSQL-7B", seven),),
        other_hubs=(("OmniSQL-7B", "Org/OmniSQL-7B"),),
    )
    card = build_card(base, tuned, ["easy"] * 100, {}, options)
    section = card.split("### Compared with other models")[1].split("###")[0]
    assert (
        "[OmniSQL-7B](https://huggingface.co/Org/OmniSQL-7B) | English (en) | 40"
        in section
    )
    assert section.rstrip().splitlines()[-1].endswith("| 2.50 | 1.00 |")
    assert (
        "Other model seconds per question | SQLinguist-4B seconds per question"
        in section
    )
    assert "same seeded sample of question indices in every language" in section
    assert "same harness, with the same prompt and scorer" in section


def test_other_hub_needs_a_matching_other_label(tmp_path: Path) -> None:
    other = _predictions(tmp_path / "other.jsonl", 5)
    with pytest.raises(SystemExit):
        _ = _run(tmp_path, {}, ("train_db",), "--other-hub", "Ghost=Org/Ghost")
    with pytest.raises(SystemExit):
        _ = _run(
            tmp_path,
            {},
            ("train_db",),
            "--other",
            f"Big-9B={other}",
            "--other-hub",
            "Big-9B",
        )
    card = _run(
        tmp_path,
        {},
        ("train_db",),
        "--other",
        f"Big-9B={other}",
        "--other-hub",
        "Big-9B=Org/Big-9B",
    )
    assert "[Big-9B](https://huggingface.co/Org/Big-9B)" in card


def test_the_reproduce_block_makes_every_row_of_the_table(tmp_path: Path) -> None:
    other = _predictions(tmp_path / "other.jsonl", 5, ("en", "it"))
    card = _run(
        tmp_path,
        {},
        ("train_db",),
        "--single-turn",
        "--base-single-turn",
        "--adapter-subfolder",
        "adapter",
        "--other",
        f"Big-9B={other}",
        "--other-hub",
        "Big-9B=Org/Big-9B",
    )
    repro = card.split("## Reproduce")[1].split("## Licence")[0]
    ours = "--dataset YOUR_KAGGLE_USER/ours"
    extra = "--extra it=/kaggle/input/ours/dev_it.jsonl"
    version = "--prompt-version v2"
    assert f"--slug sqlpilot-base {ours} --single-turn {extra} {version}\n" in repro
    assert (
        f"--model /kaggle/input/tuned/adapter --single-turn {extra} {version}\n"
        in repro
    )
    assert (
        f"--slug sqlpilot-big-9b {ours} --hub-model Org/Big-9B"
        f" --languages en,it --limit 20 {extra} {version}\n"
    ) in repro
    assert "pull --user YOUR_KAGGLE_USER --slug sqlpilot-big-9b --out out\n" in repro
    assert (
        "uv run pilot-charts out/predictions-base.jsonl out/predictions-adapter.jsonl"
        " --dev-json dev_en.json --out charts --machine-made it\n"
    ) in repro
    assert (
        "uv run pilot-demo out/predictions-base.jsonl out/predictions-adapter.jsonl"
        " --dev-json dev_en.json --out demo --machine-made it"
        " --extra it=dev_it.jsonl\n"
    ) in repro
    assert (
        "download the `adapter` folder from https://huggingface.co/someone/model"
        " and upload it as a Kaggle dataset named `tuned`"
    ) in repro
    assert "--single-turn" not in _run(tmp_path, {}).split("## Reproduce")[1]


def test_optional_training_keys_are_printed_when_given(tmp_path: Path) -> None:
    card = _run(
        tmp_path,
        {"scheduler": "cosine", "dropout": 0.05, "filters": ["length", "language"]},
    )
    assert "- Learning rate scheduler: cosine\n" in card
    assert "- LoRA dropout: 0.05\n" in card
    assert "- Data filters: length, language\n" in card
    assert "scheduler" not in _run(tmp_path, {})


def test_the_snippet_opens_the_database_read_only_with_a_worked_example() -> None:
    card = _card({"en": (4, 2)})
    assert 'sqlite3.connect(f"file:{db_path}?mode=ro&immutable=1", uri=True)' in card
    assert "concert_singer" in card
    assert '"How many singers do we have?"' in card
    assert "SELECT count(*) FROM singer" in card


def test_a_script_note_appears_only_at_the_first_mention(tmp_path: Path) -> None:
    card = _run(
        tmp_path, {}, ("train_db",), "--machine-made", "hi", languages=("en", "hi")
    )
    body = card.split("---", 2)[2]
    assert body.count("Hindi (hi, Devanagari)") == 1
    assert body.count("Hindi (hi)") > 3
    assert body.index("Hindi (hi, Devanagari)") < body.index("Hindi (hi)")


def test_test_sets_names_the_translation_service_and_limitations_the_gold_habits(
    tmp_path: Path,
) -> None:
    card = _run(tmp_path, {})
    sets = card.split("## Test sets")[1].split("##")[0]
    assert (
        "made with Adaption's Adaptive Data, the same service that translated" in sets
    )
    assert "Spider's gold query habits" in card.split("## Limitations")[1]
    assert "> against >=" in card


def test_the_model_gets_a_citation_and_a_given_bibtex_file_is_appended(
    tmp_path: Path,
) -> None:
    bib = tmp_path / "extra.bib"
    _ = bib.write_text("@article{omni, title = {OmniSQL}}\n", encoding="utf-8")
    card = _run(tmp_path, {}, ("train_db",), "--extra-citations", str(bib))
    block = card.split("```bibtex")[1]
    assert "@misc{someone-model," in block
    assert "url = {https://huggingface.co/someone/model}" in block
    assert block.rstrip().endswith("@article{omni, title = {OmniSQL}}\n```")
    assert "@article{omni" not in _run(tmp_path, {})


def _ablation_card(languages: dict[str, tuple[int, int]]) -> str:
    base, tuned = _pair(languages)
    options = CardOptions(
        ("it",),
        "someone/data",
        "mit",
        "someone/model",
        "disjoint",
        ablations=(("English-only", base),),
        ablation_notes=(("English-only", "Trained on English rows only."),),
    )
    return build_card(base, tuned, ["easy"] * 100, {}, options)


def test_the_ablation_section_names_ahead_behind_and_within_noise() -> None:
    card = _ablation_card({"en": (4, 2), "de": (2, 4), "fr": (3, 3), "it": (4, 2)})
    section = card.split("### Ablation: English-only")[1].split("\n### ")[0]
    assert "Trained on English rows only." in section
    assert "SQLinguist-4B is ahead of English-only in English (en)" in section
    assert "SQLinguist-4B is behind English-only in German (de)" in section
    assert "within noise" in section
    assert "| English (en) | 100 | 25.0% (25) | 50.0% (50) | +25.0 |" in section
    assert section.index("English (en)") < section.index("Machine-translated")
    assert section.index("Machine-translated") < section.index("| Italian (it)")


def test_an_ablation_must_cover_the_same_questions_as_the_tuned_file() -> None:
    base, tuned = _pair({"en": (4, 2), "de": (4, 2)})
    options = CardOptions(
        ("it",),
        "someone/data",
        "mit",
        "someone/model",
        "disjoint",
        ablations=(("A", [p for p in base if p["language"] != "de"]),),
        ablation_notes=(("A", "Note."),),
    )
    with pytest.raises(ValueError, match="exactly the tuned questions"):
        _ = build_card(base, tuned, ["easy"] * 100, {}, options)
    short = replace(options, ablations=(("A", base[:10] + base[100:]),))
    with pytest.raises(ValueError, match="exactly the tuned questions"):
        _ = build_card(base, tuned, ["easy"] * 100, {}, short)


def test_the_ablation_pooled_line_covers_human_checked_languages_only() -> None:
    card = _ablation_card({"en": (4, 2), "de": (4, 2), "it": (2, 4)})
    line = "the change is +25.0 points, with a 95% interval of ["
    assert line in card


def test_the_pooled_ablation_sentence_says_the_direction_without_a_signed_zero() -> (
    None
):
    def pooled(low: float, high: float) -> str:
        middle = (low + high) / 2
        overall = Difference(
            "all", 100, 0.5, 0.5, middle, (low, high), cast("Any", None)
        )
        return ablation_reading("A", {}, [], overall)

    assert "SQLinguist-4B is behind A overall." in pooled(-0.022, -0.0004)
    assert "[-2.2, -0.04]" in pooled(-0.022, -0.0004)
    assert "SQLinguist-4B is ahead of A overall." in pooled(0.0004, 0.022)
    assert "[+0.04, +2.2]" in pooled(0.0004, 0.022)
    assert "within noise, since the interval includes zero" in pooled(-0.0004, 0.022)
    assert "-0.0," not in pooled(-0.022, -0.0004)


def test_an_ablation_without_a_note_is_refused_by_name() -> None:
    base, tuned = _pair({"en": (4, 2)})
    options = CardOptions(
        ("it",),
        "someone/data",
        "mit",
        "someone/model",
        "disjoint",
        ablations=(("Lonely", base),),
    )
    with pytest.raises(ValueError, match="Lonely"):
        _ = build_card(base, tuned, ["easy"] * 100, {}, options)


def test_duplicate_ablation_labels_and_notes_are_refused(tmp_path: Path) -> None:
    ablation = _predictions(tmp_path / "ablation.jsonl", 5)
    note = ("--ablation-note", "Solo=Fewer rows.")
    with pytest.raises(SystemExit):
        _ = _run(
            tmp_path,
            {},
            ("train_db",),
            "--ablation",
            f"Solo={ablation}",
            "--ablation",
            f"Solo={ablation}",
            *note,
        )
    with pytest.raises(SystemExit):
        _ = _run(
            tmp_path, {}, ("train_db",), "--ablation", f"Solo={ablation}", *note, *note
        )


def test_every_ablation_needs_a_note_and_every_note_an_ablation(
    tmp_path: Path,
) -> None:
    ablation = _predictions(tmp_path / "ablation.jsonl", 5)
    with pytest.raises(SystemExit):
        _ = _run(tmp_path, {}, ("train_db",), "--ablation", f"Solo={ablation}")
    with pytest.raises(SystemExit):
        _ = _run(tmp_path, {}, ("train_db",), "--ablation-note", "Ghost=Something.")
    card = _run(
        tmp_path,
        {},
        ("train_db",),
        "--ablation",
        f"Solo={ablation}",
        "--ablation-note",
        "Solo=Fewer rows.",
    )
    assert "### Ablation: Solo" in card
    assert "Fewer rows." in card


def test_bird_files_with_different_question_ids_are_refused() -> None:
    base, tuned = _pair({"en": (4, 2)})
    options = replace(
        _options(),
        bird=(
            ("Full", _answers({"bird": range(40)}, 4)),
            ("Partial", _answers({"bird": range(10)}, 1)),
        ),
    )
    with pytest.raises(ValueError, match="BIRD files answered different questions"):
        _ = build_card(base, tuned, ["easy"] * 100, {}, options)


def test_bird_rows_get_their_own_section_and_stay_out_of_the_spider_numbers() -> None:
    base, tuned = _pair({"en": (4, 2)})
    bird = _answers({"bird": range(40)}, 4)
    plain = _card({"en": (4, 2)})
    options = replace(_options(), bird=(("OmniSQL-7B", bird),))
    card = build_card(base, tuned, ["easy"] * 100, {}, options)
    assert "### BIRD dev (English)" in card
    assert "never trained on BIRD" in card
    assert "OmniSQL was trained on BIRD train" in card
    assert "| OmniSQL-7B | 40 | 25.0% (10) | [" in card
    assert "| 1.00 |" in card
    assert "BIRD dev" not in plain
    assert "English (en) | 100" in card
    assert "bird" not in card.split("### BIRD dev (English)")[0].lower().replace(
        "bird dev", ""
    )


def test_bird_overlap_adds_accuracy_without_the_named_databases() -> None:
    bird = _answers({"bird": range(40)}, 4)
    options = replace(
        _options(),
        bird=(("OmniSQL-7B", bird),),
        bird_overlap=("formula_1",),
        bird_db_ids=tuple("formula_1" if i < 10 else "other" for i in range(40)),
    )
    card = build_card(*_pair({"en": (4, 2)}), ["easy"] * 100, {}, options)
    assert "| Accuracy without overlap |" in card
    assert "| 23.3% (7) |" in card
    assert "formula_1 (10 of 40 questions)" in card
    assert "Accuracy without overlap" not in _card({"en": (4, 2)})


def test_bird_trained_changes_the_training_sentence() -> None:
    bird = _answers({"bird": range(40)}, 4)
    options = replace(_options(), bird=(("OmniSQL-7B", bird),), bird_trained=True)
    card = build_card(*_pair({"en": (4, 2)}), ["easy"] * 100, {}, options)
    assert "never trained on BIRD" not in card
    assert "birdsql/bird23-train-filtered" in card
    assert "hints kept in English" in card


def test_bird_overlap_needs_bird_predictions_and_dev(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    required = [
        "--dev-json", "d.json", "--training", "t.json", "--hf-dataset", "x/y",
        "--license", "mit", "--model-id", "x/m", "--out", str(tmp_path),
    ]  # fmt: skip
    for extra in (["--bird", "L=p"], ["--bird-dev", "d.json"], []):
        with pytest.raises(SystemExit):
            main(["a", "b", *required, "--bird-overlap", "formula_1", *extra])
        assert "--bird-overlap needs --bird and --bird-dev" in capsys.readouterr().err


def test_bird_overlap_database_missing_from_the_dev_file_is_refused() -> None:
    options = replace(
        _options(),
        bird=(("OmniSQL-7B", _answers({"bird": range(40)}, 4)),),
        bird_overlap=("formula1",),
        bird_db_ids=("formula_1",) * 40,
    )
    with pytest.raises(ValueError, match="formula1"):
        _ = build_card(*_pair({"en": (4, 2)}), ["easy"] * 100, {}, options)


def test_bird_dev_file_shorter_than_the_predictions_is_refused() -> None:
    options = replace(
        _options(),
        bird=(("OmniSQL-7B", _answers({"bird": range(40)}, 4)),),
        bird_overlap=("formula_1",),
        bird_db_ids=("formula_1",) * 20,
    )
    with pytest.raises(ValueError, match="20 questions"):
        _ = build_card(*_pair({"en": (4, 2)}), ["easy"] * 100, {}, options)


def test_bird_trained_card_does_not_claim_spider_only_training_or_no_hints() -> None:
    options = replace(
        _options(),
        bird=(("OmniSQL-7B", _answers({"bird": range(40)}, 4)),),
        bird_trained=True,
    )
    card = build_card(*_pair({"en": (4, 2)}), ["easy"] * 100, {}, options)
    assert "Hints are untested" not in card


def test_bird_trained_training_data_names_both_sources(tmp_path: Path) -> None:
    card = _run(tmp_path, {}, ("a", "b"), "--bird-trained")
    assert "2 Spider and BIRD train databases" in card
    assert "come from Spider and BIRD" in card


def test_the_hardware_option_replaces_the_kaggle_sentence() -> None:
    assert "on a Kaggle T4" in _card({"en": (4, 2)})
    card = _card({"en": (4, 2)}, replace(_options(), hardware="on an RTX 4090"))
    assert "greedy with thinking off, on an RTX 4090. Changes are" in card
    assert "Kaggle T4" not in card


def test_other_models_scored_with_another_prompt_version_are_not_called_the_same() -> (
    None
):
    base, tuned = _pair({"en": (4, 2)})
    others = (("OmniSQL-7B", _answers({"en": range(100)}, 3)),)
    same = replace(_options(), others=others, other_prompt_version="v2")
    card = build_card(base, tuned, ["easy"] * 100, {}, same)
    assert "with the same prompt and scorer" in card
    options = replace(_options(), others=others, other_prompt_version="v1")
    card = build_card(base, tuned, ["easy"] * 100, {}, options)
    assert "same prompt and scorer" not in card
    assert "The other models got prompt version v1" in card
    assert "SQLinguist-4B got prompt version v2" in card


def test_other_models_reproduce_lines_carry_their_own_prompt_version() -> None:
    base, tuned = _pair({"en": (4, 2)})
    options = replace(
        _options(),
        others=(("OmniSQL-7B", _answers({"en": range(100)}, 3)),),
        other_hubs=(("OmniSQL-7B", "Org/OmniSQL-7B"),),
        other_prompt_version="v1",
    )
    card = build_card(base, tuned, ["easy"] * 100, {}, options)
    other = next(x for x in card.splitlines() if "--hub-model Org/OmniSQL-7B" in x)
    assert other.endswith("--prompt-version v1")
    tuned_line = next(x for x in card.splitlines() if "--slug sqlpilot-tuned" in x)
    assert tuned_line.endswith("--prompt-version v2")


def test_a_previous_release_gets_its_own_heading() -> None:
    base, tuned = _pair({"en": (4, 2)})
    options = replace(
        _options(),
        ablations=(("SQLinguist-4B v1", base),),
        ablation_notes=(("SQLinguist-4B v1", "The first release."),),
        previous=("SQLinguist-4B v1",),
    )
    card = build_card(base, tuned, ["easy"] * 100, {}, options)
    assert "### Previous release: SQLinguist-4B v1" in card
    assert "### Ablation: SQLinguist-4B v1" not in card
    assert "### Ablation: English-only" in _ablation_card({"en": (4, 2)})


def test_previous_needs_a_matching_ablation(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        _ = _run(tmp_path, {}, ("train_db",), "--previous", "nothing")


def test_the_bird_note_and_the_bird_measurement_reach_the_card() -> None:
    bird = _answers({"bird": range(40)}, 4)
    options = replace(
        _options(), bird=(("OmniSQL-7B", bird),), bird_note="Run on a local GPU."
    )
    card = build_card(*_pair({"en": (4, 2)}), ["easy"] * 100, {}, options)
    assert "Run on a local GPU." in card.split("### BIRD dev (English)")[1]
    assert "measured on Spider and BIRD dev" in card
    assert "Spider dev and BIRD dev have been public" in card
    assert "measured on Spider only" in _card({"en": (4, 2)})


def _sourced(tmp_path: Path, rows: list[dict[str, str]], notes: list[str]) -> str:
    dev = tmp_path / "dev.json"
    _ = dev.write_text(
        json.dumps([{"sql": EASY, "db_id": "dev_db"}] * 20), encoding="utf-8"
    )
    manifest = tmp_path / "manifest.jsonl"
    _ = manifest.write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")
    info = tmp_path / "training.json"
    _ = info.write_text(
        json.dumps({"train_file": manifest.name, "data_notes": notes}),
        encoding="utf-8",
    )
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
        "mit",
        "--out",
        str(tmp_path / "card"),
    ])
    return (tmp_path / "card" / "README.md").read_text(encoding="utf-8")


def test_rows_with_a_source_get_a_licence_table_and_the_notes(tmp_path: Path) -> None:
    rows = [
        {"source": "spider", "licence": "CC BY-SA 4.0", "db_id": "a", "language": "en"},
        {"source": "spider", "licence": "CC BY-SA 4.0", "db_id": "b", "language": "de"},
        {"source": "synsql", "licence": "Apache-2.0", "db_id": "c", "language": "en"},
    ]
    card = _sourced(tmp_path, rows, ["formula_1 was removed from the rows."])
    assert "from 3 Spider and SynSQL-2.5M train databases." in card
    assert "| Spider | CC BY-SA 4.0 | 2 | 2 |" in card
    assert "| SynSQL-2.5M | Apache-2.0 | 1 | 1 |" in card
    assert "formula_1 was removed from the rows." in card


def test_a_training_row_in_a_bird_dev_database_is_refused(tmp_path: Path) -> None:
    bird = tmp_path / "bird.json"
    _ = bird.write_text(
        json.dumps([{"db_id": "formula_1"}, {"db_id": "other"}]), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="formula_1"):
        _ = _run(
            tmp_path,
            {},
            ("formula_1",),
            "--bird",
            f"X={_predictions(tmp_path / 'b.jsonl', 2, ('bird',))}",
            "--bird-dev",
            str(bird),
        )
    card = _run(
        tmp_path,
        {},
        ("train_db",),
        "--bird",
        f"X={_predictions(tmp_path / 'b.jsonl', 2, ('bird',))}",
        "--bird-dev",
        str(bird),
    )
    assert "Nor does any of the 2 BIRD dev databases." in card
