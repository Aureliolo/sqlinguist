"""Staging the kernel and building the Kaggle commands."""

import argparse
import contextlib
import json
from importlib.metadata import version
from pathlib import Path

import pytest

from sqlpilot.kaggle_cli import (
    SLUG,
    build_script,
    kernel_path_errors,
    main,
    pilot_args,
    pull_command,
    push_command,
    stage,
)


def test_the_script_is_one_self_contained_file() -> None:
    script = build_script()
    _ = compile(script, "pilot.py", "exec")
    assert script.startswith("from __future__ import annotations")
    assert "pip" in script.split("def ")[0]
    assert "sqlpilot" not in script
    assert "def execution_match(" in script
    assert "def run(" in script
    locked = version("sqlparse")
    assert f"sqlparse=={locked}" in script.split("def ")[0]


def test_staging_writes_the_script_and_metadata_for_a_t4_with_internet(
    tmp_path: Path,
) -> None:
    stage(tmp_path, "someone")
    metadata = json.loads((tmp_path / "kernel-metadata.json").read_text("utf-8"))
    assert metadata["id"] == f"someone/{SLUG}"
    assert metadata["code_file"] == "pilot.py"
    assert metadata["kernel_type"] == "script"
    assert metadata["enable_gpu"] is True
    assert metadata["enable_internet"] is True
    assert (tmp_path / "pilot.py").read_text("utf-8") == build_script()


def test_push_asks_for_a_t4(tmp_path: Path) -> None:
    command = push_command(tmp_path)
    assert command[1:3] == ["kernels", "push"]
    assert command[command.index("--accelerator") + 1] == "NvidiaTeslaT4"
    assert command[command.index("-p") + 1] == str(tmp_path)


def test_pull_downloads_the_kernel_output(tmp_path: Path) -> None:
    command = pull_command("someone", tmp_path)
    assert command[1:3] == ["kernels", "output"]
    assert f"someone/{SLUG}" in command
    assert command[command.index("-p") + 1] == str(tmp_path)


def test_pilot_arguments_are_written_into_the_script_and_datasets_attached(
    tmp_path: Path,
) -> None:
    args = ["--model", "/kaggle/input/tuned", "--languages", "en,it"]
    stage(tmp_path, "someone", ["someone/tuned"], args)
    script = (tmp_path / "pilot.py").read_text("utf-8")
    assert f"    main({args!r})" in script
    _ = compile(script, "pilot.py", "exec")
    metadata = json.loads((tmp_path / "kernel-metadata.json").read_text("utf-8"))
    assert metadata["dataset_sources"] == ["someone/tuned"]
    assert metadata["enable_gpu"] is True
    assert metadata["enable_internet"] is True


def _push(
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
    staged: list[Path],
    ran: list[list[str]],
) -> None:

    def fake_stage(directory: Path, *_args: object, **_kwargs: object) -> None:
        staged.append(directory)

    def fake_run(command: list[str], **_kwargs: object) -> None:
        ran.append(command)

    monkeypatch.setattr("sqlpilot.kaggle_cli.stage", fake_stage)
    monkeypatch.setattr("sqlpilot.kaggle_cli.subprocess.run", fake_run)
    main(["push", "--user", "someone", *argv])


@pytest.mark.parametrize(
    "argv",
    [
        ["--extra", "it=C:/Program Files/Git/kaggle/input/x/dev_it.json"],
        ["--model", "C:/Program Files/Git/kaggle/input/sqlinguist-lora"],
        ["--resume", "C:/Program Files/Git/kaggle/working/p.json"],
    ],
)
def test_push_refuses_a_path_git_bash_rewrote(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], argv: list[str]
) -> None:
    monkeypatch.setenv("MSYSTEM", "MINGW64")
    staged: list[Path] = []
    ran: list[list[str]] = []
    with pytest.raises(SystemExit) as raised:
        _push(monkeypatch, argv, staged, ran)
    assert raised.value.code == 2
    assert "MSYS_NO_PATHCONV=1" in capsys.readouterr().err
    assert staged == []
    assert ran == []


@pytest.mark.parametrize(
    ("argv", "message", "hinted"),
    [
        (["--extra", "it"], "LANG=PATH", False),
        (["--model", "kaggle/input/x"], "not an absolute path", False),
        (["--model", "C:\\Git\\kaggle\\input\\x"], "not an absolute path", True),
    ],
)
def test_push_hints_at_git_bash_only_for_a_rewritten_path(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    message: str,
    *,
    hinted: bool,
) -> None:
    monkeypatch.setenv("MSYSTEM", "MINGW64")
    with pytest.raises(SystemExit):
        _push(monkeypatch, argv, [], [])
    err = capsys.readouterr().err
    assert message in err
    assert ("MSYS_NO_PATHCONV=1" in err) is hinted


def test_push_gives_no_hint_for_a_local_kaggle_folder_outside_git_bash(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("MSYSTEM", raising=False)
    with pytest.raises(SystemExit):
        _push(monkeypatch, ["--model", "D:\\work\\kaggle\\lora"], [], [])
    err = capsys.readouterr().err
    assert "not an absolute path" in err
    assert "MSYS_NO_PATHCONV=1" not in err


def test_push_stages_kaggle_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    staged: list[Path] = []
    ran: list[list[str]] = []
    _push(
        monkeypatch,
        [
            "--model",
            "/kaggle/input/sqlinguist-lora",
            "--extra",
            "it=/kaggle/input/x/dev_it.json",
        ],
        staged,
        ran,
    )
    assert len(staged) == 1
    assert len(ran) == 1


def test_a_prompt_version_other_than_the_default_reaches_the_pilot() -> None:
    parsed = argparse.Namespace(
        model=None,
        hub_model=None,
        languages=None,
        resume=None,
        extra=[],
        single_turn=False,
        keep_raw=False,
        bare_sql=False,
        limit=None,
        prompt_version="v1",
        bird=None,
    )
    assert pilot_args(parsed) == ["--prompt-version", "v1"]


def test_push_options_become_pilot_arguments() -> None:
    parsed = argparse.Namespace(
        model="/m",
        hub_model=None,
        languages="en,it",
        resume="/r",
        extra=["it=/x", "hi=/y"],
        single_turn=True,
        keep_raw=False,
        bare_sql=False,
        limit=None,
        prompt_version="v2",
        bird=None,
    )
    assert pilot_args(parsed) == [
        "--model", "/m", "--languages", "en,it", "--resume", "/r",
        "--extra", "it=/x", "--extra", "hi=/y", "--single-turn",
    ]  # fmt: skip
    empty = argparse.Namespace(
        model=None,
        hub_model=None,
        languages=None,
        resume=None,
        extra=[],
        single_turn=False,
        keep_raw=False,
        bare_sql=False,
        limit=None,
        prompt_version="v2",
        bird=None,
    )
    assert pilot_args(empty) == []
    limited = argparse.Namespace(
        model=None,
        hub_model=None,
        languages=None,
        resume=None,
        extra=[],
        single_turn=False,
        keep_raw=False,
        bare_sql=False,
        limit=50,
        prompt_version="v2",
        bird=None,
    )
    assert pilot_args(limited) == ["--limit", "50"]


def test_push_stages_a_hub_model_and_refuses_it_with_model() -> None:
    parsed = argparse.Namespace(
        model=None,
        hub_model="org/Some-7B",
        languages=None,
        resume=None,
        extra=[],
        single_turn=False,
        keep_raw=False,
        bare_sql=False,
        limit=300,
        prompt_version="v2",
        bird=None,
    )
    assert pilot_args(parsed) == ["--hub-model", "org/Some-7B", "--limit", "300"]


def test_push_passes_keep_raw_and_bare_sql_to_the_pilot() -> None:
    parsed = argparse.Namespace(
        model=None,
        hub_model=None,
        languages=None,
        resume=None,
        extra=[],
        single_turn=False,
        keep_raw=True,
        bare_sql=True,
        limit=None,
        prompt_version="v2",
        bird="/kaggle/input/bird-dev",
    )
    assert pilot_args(parsed) == [
        "--bird", "/kaggle/input/bird-dev", "--keep-raw", "--bare-sql",
    ]  # fmt: skip


def test_push_refuses_a_hub_model_with_model_before_running_kaggle(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[object] = []
    monkeypatch.setattr("sqlpilot.kaggle_cli.subprocess.run", calls.append)
    with pytest.raises(SystemExit):
        main([
            "push", "--user", "u", "--model", "/kaggle/input/m", "--hub-model", "a/b",
        ])  # fmt: skip
    assert "not allowed with argument" in capsys.readouterr().err
    assert calls == []


def test_push_refuses_an_empty_hub_model(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[object] = []
    monkeypatch.setattr("sqlpilot.kaggle_cli.subprocess.run", calls.append)
    with pytest.raises(SystemExit):
        main(["push", "--user", "u", "--hub-model", ""])
    assert "cannot be empty" in capsys.readouterr().err
    assert calls == []


def test_push_writes_the_hub_model_into_the_staged_script(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def fake_run(*_args: object, **_kwargs: object) -> None:
        return None

    def fake_directory(**_kwargs: object) -> contextlib.AbstractContextManager[str]:
        return contextlib.nullcontext(str(tmp_path))

    monkeypatch.setattr("sqlpilot.kaggle_cli.subprocess.run", fake_run)
    monkeypatch.setattr(
        "sqlpilot.kaggle_cli.tempfile.TemporaryDirectory", fake_directory
    )
    main(["push", "--user", "u", "--hub-model", "org/Some-7B"])
    script = (tmp_path / "pilot.py").read_text("utf-8")
    assert "main(['--hub-model', 'org/Some-7B'])" in script


def test_push_refuses_a_limit_below_one_before_pushing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[object] = []
    monkeypatch.setattr("sqlpilot.kaggle_cli.subprocess.run", calls.append)
    for bad in ("0", "-3"):
        with pytest.raises(SystemExit):
            main(["push", "--user", "someone", "--limit", bad])
    assert not calls


def test_limit_is_forwarded_to_the_kernel(tmp_path: Path) -> None:
    stage(tmp_path, "someone", [], ["--limit", "50"])
    assert "    main(['--limit', '50'])" in (tmp_path / "pilot.py").read_text("utf-8")


def test_kernel_is_private_unless_public_is_asked(tmp_path: Path) -> None:
    private, public = tmp_path / "a", tmp_path / "b"
    private.mkdir()
    public.mkdir()
    stage(private, "someone")
    stage(public, "someone", public=True)
    flags = [
        json.loads((d / "kernel-metadata.json").read_text("utf-8"))["is_private"]
        for d in (private, public)
    ]
    assert flags == [True, False]


def test_push_public_flag_reaches_the_staged_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[bool] = []

    def fake_run(command: list[str], *, check: bool) -> None:
        assert check
        path = Path(command[command.index("-p") + 1])
        meta = json.loads((path / "kernel-metadata.json").read_text("utf-8"))
        seen.append(meta["is_private"])

    monkeypatch.setattr("sqlpilot.kaggle_cli.subprocess.run", fake_run)
    main(["push", "--user", "someone"])
    main(["push", "--user", "someone", "--public"])
    assert seen == [True, False]


def test_push_slug_names_the_kernel_id_and_title(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[dict[str, str]] = []

    def fake_run(command: list[str], *, check: bool) -> None:
        assert check
        path = Path(command[command.index("-p") + 1])
        seen.append(json.loads((path / "kernel-metadata.json").read_text("utf-8")))

    monkeypatch.setattr("sqlpilot.kaggle_cli.subprocess.run", fake_run)
    main(["push", "--user", "someone", "--slug", "sqlinguist-tuned"])
    assert seen[0]["id"] == "someone/sqlinguist-tuned"
    assert seen[0]["title"] == "sqlinguist tuned"


def test_pull_slug_asks_kaggle_for_that_kernel(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[list[str]] = []

    def fake_run(command: list[str], *, check: bool) -> None:
        assert check
        calls.append(command)

    monkeypatch.setattr("sqlpilot.kaggle_cli.subprocess.run", fake_run)
    main([
        "pull",
        "--user",
        "someone",
        "--out",
        str(tmp_path),
        "--slug",
        "sqlinguist-tuned",
    ])
    assert "someone/sqlinguist-tuned" in calls[0]


@pytest.mark.parametrize("bad", ["Bad_Slug", "abcd", "a--bcde", "-abcde", "x" * 51])
def test_a_bad_slug_exits_and_stages_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, bad: str
) -> None:
    calls: list[object] = []
    monkeypatch.setattr("sqlpilot.kaggle_cli.subprocess.run", calls.append)
    for argv in (
        ["push", "--user", "someone", "--slug", bad],
        ["pull", "--user", "someone", "--out", str(tmp_path), "--slug", bad],
    ):
        with pytest.raises(SystemExit):
            main(argv)
    assert not calls


def test_a_bird_run_passes_its_folder_and_needs_a_kaggle_path() -> None:
    parsed = argparse.Namespace(
        model=None,
        hub_model="org/Some-7B",
        languages=None,
        resume=None,
        extra=[],
        single_turn=False,
        keep_raw=False,
        bare_sql=False,
        limit=None,
        prompt_version="v2",
        bird="/kaggle/input/bird-dev",
    )
    assert pilot_args(parsed) == [
        "--hub-model", "org/Some-7B", "--bird", "/kaggle/input/bird-dev",
    ]  # fmt: skip
    assert kernel_path_errors(parsed) == []
    parsed.bird = "bird-dev"
    assert "--bird path" in kernel_path_errors(parsed)[0]
    assert "def bird_match(" in build_script()
