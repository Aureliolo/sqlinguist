"""Push the pilot as a Kaggle kernel on a T4 with internet, and pull its output.

Usage: pilot-kaggle push --user NAME [--dataset REF] [--model PATH | --hub-model ID]
                         [--languages en,de] [--bird PATH] [--extra LANG=PATH]
                         [--resume PATH] [--single-turn] [--keep-raw] [--bare-sql]
                         [--prompt-version v1|v2] [--limit N] [--slug SLUG] [--public]
       pilot-kaggle pull --user NAME --out DIR [--slug SLUG]
Needs KAGGLE_API_TOKEN in the environment.
"""

import argparse
import json
import os
import re
import subprocess  # ruff: ignore[suspicious-subprocess-import] - runs the fixed kaggle command
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, cast

from sqlpilot.pilot import DEFAULT_PROMPT_VERSION, SYSTEM_PROMPTS, hub_id

if TYPE_CHECKING:
    from collections.abc import Sequence

SLUG = "adaption-sql-pilot"
SLUG_PATTERN = re.compile(r"(?=.{5,50}$)[a-z0-9]+(-[a-z0-9]+)*")
SCRIPT = "pilot.py"
# The console script from the same environment, so the right kaggle always runs.
KAGGLE = str(Path(sys.executable).parent / "kaggle")
HINT = "Set MSYS_NO_PATHCONV=1 when running from Git Bash."
REWRITTEN = re.compile(r"[A-Za-z]:[\\/].*kaggle[\\/]")
MAIN_CALL = "    main()\n"
IMPORT_LINE = (
    "from sqlpilot.execacc import bird_match, choose, execution_match, open_readonly\n"
)


def preamble() -> str:
    # sqlparse is pinned to the locked version so the kernel scores as the tests do.
    return (
        "from __future__ import annotations\n\n"
        "import subprocess\nimport sys\n\n"
        "subprocess.run(\n"
        '    [sys.executable, "-m", "pip", "install", "-q"]\n'
        '    + ["transformers==5.27.1", "peft==0.22.0",'
        f' "sqlparse=={version("sqlparse")}"],\n'
        "    check=True,\n)\n\n"
    )


def build_script(pilot_args: Sequence[str] = ()) -> str:
    """Join the pilot and its execution scorer, since a Kaggle script is one file.

    A kernel takes no command line, so pilot_args are written into the main call.
    """
    package = Path(__file__).parent
    pilot = (package / "pilot.py").read_text(encoding="utf-8")
    scorer = (package / "execacc.py").read_text(encoding="utf-8")
    script = pilot.replace(IMPORT_LINE, scorer + "\n")
    return preamble() + script.replace(MAIN_CALL, f"    main({list(pilot_args)!r})\n")


def stage(  # ruff: ignore[too-many-parameters] - one metadata field per option
    directory: Path,
    user: str,
    datasets: Sequence[str] = (),
    pilot_args: Sequence[str] = (),
    slug: str = SLUG,
    *,
    public: bool = False,
) -> None:
    metadata = {
        "id": f"{user}/{slug}",
        "title": slug.replace("-", " "),
        "code_file": SCRIPT,
        "language": "python",
        "kernel_type": "script",
        "is_private": not public,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": list(datasets),
    }
    _ = (directory / SCRIPT).write_text(build_script(pilot_args), encoding="utf-8")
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


def pull_command(user: str, out: Path, slug: str = SLUG) -> list[str]:
    return [
        KAGGLE,
        "kernels",
        "output",
        f"{user}/{slug}",
        "-p",
        str(out),
    ]


def slug_arg(value: str) -> str:
    if not SLUG_PATTERN.fullmatch(value):
        message = (
            f"invalid slug {value!r}: use 5 to 50 lowercase letters, digits"
            " and single hyphens"
        )
        raise argparse.ArgumentTypeError(message)
    return value


def pilot_args(args: argparse.Namespace) -> list[str]:
    options: dict[str, str | None] = {
        "--model": args.model,
        "--hub-model": args.hub_model,
        "--languages": args.languages,
        "--bird": args.bird,
        "--resume": args.resume,
        "--limit": None if args.limit is None else str(args.limit),
        "--prompt-version": None
        if args.prompt_version == DEFAULT_PROMPT_VERSION
        else args.prompt_version,
    }
    given = [
        x for key, value in options.items() if value is not None for x in (key, value)
    ]
    extra = cast("list[str]", args.extra)
    flags = [
        flag
        for flag, wanted in (
            ("--single-turn", args.single_turn),
            ("--keep-raw", args.keep_raw),
            ("--bare-sql", args.bare_sql),
        )
        if wanted
    ]
    return given + [x for value in extra for x in ("--extra", value)] + flags


def kernel_path_errors(args: argparse.Namespace) -> list[str]:
    """Git Bash rewrites /kaggle/... into a Windows path before argparse sees it."""
    extra = cast("list[str]", args.extra)
    errors = [f"--extra {x!r} needs the shape LANG=PATH" for x in extra if "=" not in x]
    given = [
        ("--model", args.model),
        ("--resume", args.resume),
        ("--bird", args.bird),
        *(("--extra", x.partition("=")[2]) for x in extra if "=" in x),
    ]
    return errors + [
        f"{flag} path {value!r} is not an absolute path under /kaggle/."
        + (" " + HINT if "MSYSTEM" in os.environ and REWRITTEN.match(value) else "")
        for flag, value in given
        if value is not None and not value.startswith("/kaggle/")
    ]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    push = commands.add_parser("push")
    _ = push.add_argument("--user", required=True)
    _ = push.add_argument("--dataset", action="append", default=[], help="USER/SLUG")
    source = push.add_mutually_exclusive_group()
    _ = source.add_argument("--model", help="kernel path of an adapter or model dir")
    _ = source.add_argument(
        "--hub-model", type=hub_id, help="Hugging Face causal LM id"
    )
    _ = push.add_argument("--languages")
    _ = push.add_argument("--bird", help="kernel path of the BIRD dev folder")
    _ = push.add_argument("--extra", action="append", default=[], help="LANG=PATH")
    _ = push.add_argument("--resume", help="kernel path of a partial predictions file")
    _ = push.add_argument(
        "--limit", type=int, help="score only N questions per language"
    )
    _ = push.add_argument(
        "--single-turn",
        action="store_true",
        help="system text in the user turn, for a train-raw.jsonl model",
    )
    _ = push.add_argument(
        "--keep-raw",
        action="store_true",
        help="write the raw model output into each prediction row",
    )
    _ = push.add_argument(
        "--bare-sql",
        action="store_true",
        help="accept an answer with no fenced block as the SQL",
    )
    _ = push.add_argument(
        "--prompt-version",
        choices=sorted(SYSTEM_PROMPTS),
        default=DEFAULT_PROMPT_VERSION,
    )
    _ = push.add_argument("--slug", type=slug_arg, default=SLUG)
    _ = push.add_argument(
        "--public", action="store_true", help="make the kernel public (default private)"
    )
    pull = commands.add_parser("pull")
    _ = pull.add_argument("--slug", type=slug_arg, default=SLUG)
    _ = pull.add_argument("--user", required=True)
    _ = pull.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "push" and args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if args.command == "push" and (errors := kernel_path_errors(args)):
        parser.error("; ".join(errors))
    if args.command == "push":
        with tempfile.TemporaryDirectory() as staging:
            stage(
                Path(staging),
                args.user,
                args.dataset,
                pilot_args(args),
                args.slug,
                public=args.public,
            )
            _ = subprocess.run(push_command(Path(staging)), check=True)  # ruff: ignore[subprocess-without-shell-equals-true] - fixed argv, no shell
    else:
        _ = subprocess.run(pull_command(args.user, args.out, args.slug), check=True)  # ruff: ignore[subprocess-without-shell-equals-true] - fixed argv, no shell


if __name__ == "__main__":
    main()
