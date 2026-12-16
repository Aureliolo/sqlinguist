"""The command reference documents every sqlpilot-data command."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_every_data_command_is_in_the_readme() -> None:
    source = (ROOT / "src/sqlpilot/data_cli.py").read_text(encoding="utf-8")
    commands = re.findall(r'add_parser\(\s*"([a-z-]+)"', source)
    readme = (ROOT / "docs" / "commands.md").read_text(encoding="utf-8")
    assert "build" in commands
    assert [x for x in commands if f"sqlpilot-data {x} " not in readme] == []
