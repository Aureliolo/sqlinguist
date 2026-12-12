"""Staging the kernel and building the Kaggle commands."""

import json
from importlib.metadata import version
from typing import TYPE_CHECKING

from sqlpilot.kaggle_cli import (
    SLUG,
    build_script,
    pull_command,
    push_command,
    stage,
)

if TYPE_CHECKING:
    from pathlib import Path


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
