"""Push the pilot as a Kaggle kernel on a T4 with internet, and pull its output.

Usage: pilot-kaggle push --user NAME
       pilot-kaggle pull --user NAME --out DIR
Needs KAGGLE_API_TOKEN in the environment.
"""

import argparse
import json
import subprocess  # ruff: ignore[suspicious-subprocess-import] - runs the fixed kaggle command
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

SLUG = "adaption-sql-pilot"
SCRIPT = "pilot.py"
# The console script from the same environment, so the right kaggle always runs.
KAGGLE = str(Path(sys.executable).parent / "kaggle")
IMPORT_LINE = "from sqlpilot.execacc import execution_match\n"


def preamble() -> str:
    # sqlparse is pinned to the locked version so the kernel scores as the tests do.
    return (
        "from __future__ import annotations\n\n"
        "import subprocess\nimport sys\n\n"
        "subprocess.run(\n"
        '    [sys.executable, "-m", "pip", "install", "-q"]\n'
        f'    + ["transformers==5.27.1", "sqlparse=={version("sqlparse")}"],\n'
        "    check=True,\n)\n\n"
    )


def build_script() -> str:
    """Join the pilot and its execution scorer, since a Kaggle script is one file."""
    package = Path(__file__).parent
    pilot = (package / "pilot.py").read_text(encoding="utf-8")
    scorer = (package / "execacc.py").read_text(encoding="utf-8")
    return preamble() + pilot.replace(IMPORT_LINE, scorer + "\n")


def stage(directory: Path, user: str) -> None:
    metadata = {
        "id": f"{user}/{SLUG}",
        "title": SLUG.replace("-", " "),
        "code_file": SCRIPT,
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
    }
    _ = (directory / SCRIPT).write_text(build_script(), encoding="utf-8")
    _ = (directory / "kernel-metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )


def push_command(directory: Path) -> list[str]:
    return [
        KAGGLE,
        "kernels",
        "push",
        "-p",
        str(directory),
        "--accelerator",
        "NvidiaTeslaT4",
    ]


def pull_command(user: str, out: Path) -> list[str]:
    return [
        KAGGLE,
        "kernels",
        "output",
        f"{user}/{SLUG}",
        "-p",
        str(out),
    ]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    push = commands.add_parser("push")
    _ = push.add_argument("--user", required=True)
    pull = commands.add_parser("pull")
    _ = pull.add_argument("--user", required=True)
    _ = pull.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "push":
        with tempfile.TemporaryDirectory() as staging:
            stage(Path(staging), args.user)
            _ = subprocess.run(push_command(Path(staging)), check=True)  # ruff: ignore[subprocess-without-shell-equals-true] - fixed argv, no shell
    else:
        _ = subprocess.run(pull_command(args.user, args.out), check=True)  # ruff: ignore[subprocess-without-shell-equals-true] - fixed argv, no shell


if __name__ == "__main__":
    main()
