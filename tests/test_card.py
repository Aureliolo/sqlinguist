"""The model card: front matter, tables, training keys, usage, contamination line."""

import json
import re
import subprocess  # ruff: ignore[suspicious-subprocess-import]
import sys
from typing import TYPE_CHECKING

import pytest

from sqlpilot.card import CardOptions, build_card, main, provenance
from sqlpilot.pilot import SYSTEM_PROMPT, build_prompt

if TYPE_CHECKING:
    from collections.abc import Sequence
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
    assert "The test sets for Italian (it) and Hindi (hi, Devanagari) are" in card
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
    assert len(cells) == 3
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
    assert "Only base right | Only tuned right" in card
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
    assert "Rows per language: en 2, de 1." in card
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
    assert "execution accuracy (EX) on the original Spider database" in card
    assert "They are not test-suite accuracy." in card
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
    assert "push --user YOUR_KAGGLE_USER --slug sqlpilot-base\n" in repro
    assert (
        "push --user YOUR_KAGGLE_USER --slug sqlpilot-tuned"
        " --dataset YOUR_KAGGLE_USER/tuned --dataset YOUR_KAGGLE_USER/ours"
        " --model /kaggle/input/tuned/adapter --single-turn"
        " --extra it=/kaggle/input/ours/dev_it.jsonl\n"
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
    assert "AutoModelForCausalLM" not in card.split("### LoRA adapter only")[1]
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
    assert "SELECT sql FROM sqlite_master" in card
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
    assert "## Licence\n\nWeights: Apache-2.0, the licence of Qwen3.5-4B.\n" in card
    assert "Training data: cc-by-sa-4.0, as stated on the card of someone/data." in card
    assert "Training data:" not in _run(tmp_path, {}).split("## Licence")[1]
    for text in ("---\ntags:\n- x\n---\n", "# Data\n", "# T\n---\nlicense: mit\n---\n"):
        _ = dataset.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match="no license"):
            _ = _run(tmp_path, {}, ("train_db",), "--dataset-card", str(dataset))


def test_the_chart_captions_say_what_the_whiskers_are() -> None:
    card = _card({"en": (4, 2)})
    assert "Whiskers: 95% bootstrap interval of each model's accuracy." in card
