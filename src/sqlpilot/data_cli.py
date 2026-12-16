"""Command line for the training data build.

Usage: sqlpilot-data filter|select|job|join|export|release|release-v2|build --help
Every path is an argument. Nothing here calls the network.
"""

import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from sqlpilot.birddata import BirdRow, load_bird, select_hard
from sqlpilot.release import write_release
from sqlpilot.spiderdata import (
    QUERY_TIMEOUT_SECONDS,
    check_overlap,
    db_ids_of,
    execution_filter,
    load_train,
    read_examples,
    read_jsonl,
    select,
    write_examples,
    write_jsonl,
)
from sqlpilot.traindata import Options, build
from sqlpilot.translation import (
    LANGUAGES,
    Translated,
    bird_examples,
    export_train,
    join_bird,
    join_translations,
    write_job,
)
from sqlpilot.v2release import write_v2


def _report(counts: dict[str, object]) -> None:
    print(json.dumps(counts))  # ruff: ignore[print] - the command's output


def _named_path(value: str) -> tuple[str, Path]:
    name, separator, path = value.partition("=")
    if not (separator and name and path):
        msg = f"{value!r} is not NAME=PATH"
        raise argparse.ArgumentTypeError(msg)
    return name, Path(path)


def _join_table(
    kept: Counter[str],
    dropped: Counter[tuple[str, str]],
    missing: Counter[str],
    languages: tuple[str, ...],
) -> None:
    print("language kept missing dropped")  # ruff: ignore[print] - the command's output
    for language in languages:
        reasons = {
            reason: n
            for (lang, reason), n in sorted(dropped.items())
            if lang == language
        }
        counts = (kept[language], missing[language])
        print(f"{language} {counts[0]} {counts[1]} {json.dumps(reasons)}")  # ruff: ignore[print] - the command's output
    unlisted = {key: n for key, n in sorted(dropped.items()) if key[0] not in languages}
    if unlisted:
        print(f"other {json.dumps({'/'.join(key): n for key, n in unlisted.items()})}")  # ruff: ignore[print] - the command's output


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    filtering = commands.add_parser(
        "filter", help="keep Spider train rows whose gold SQL runs"
    )
    _ = filtering.add_argument("--spider", type=Path, required=True)
    _ = filtering.add_argument("--out", type=Path, required=True)
    _ = filtering.add_argument(
        "--test-set",
        action="append",
        required=True,
        type=_named_path,
        metavar="NAME=PATH",
        help="a JSON list with db_id per item, repeat for each test set",
    )
    _ = filtering.add_argument("--timeout", type=float, default=QUERY_TIMEOUT_SECONDS)

    selecting = commands.add_parser("select", help="pick a stratified sample")
    _ = selecting.add_argument("--rows", type=Path, required=True)
    _ = selecting.add_argument("--out", type=Path, required=True)
    _ = selecting.add_argument("--count", type=int, default=2500)
    _ = selecting.add_argument("--seed", type=int, default=0)

    job = commands.add_parser(
        "job", help="write the translation upload and its parameters"
    )
    _ = job.add_argument("--rows", type=Path, required=True)
    _ = job.add_argument("--out", type=Path, required=True)
    _ = job.add_argument("--languages", nargs="+", default=list(LANGUAGES))

    joining = commands.add_parser("join", help="join translations back and check them")
    _ = joining.add_argument("--rows", type=Path, required=True)
    _ = joining.add_argument("--translated", type=Path, required=True)
    _ = joining.add_argument("--out", type=Path, required=True)
    _ = joining.add_argument("--languages", nargs="+", default=list(LANGUAGES))

    exporting = commands.add_parser(
        "export", help="write train.jsonl, train-raw.jsonl and the audit samples"
    )
    _ = exporting.add_argument("--spider", type=Path, required=True)
    _ = exporting.add_argument("--rows", type=Path, required=True)
    _ = exporting.add_argument("--joined", type=Path, required=True)
    _ = exporting.add_argument("--out-dir", type=Path, required=True)
    _ = exporting.add_argument("--holdout-dbs", type=int, default=0)

    second = commands.add_parser(
        "release-v2",
        help="write the dataset folder with the v2 config the model was trained on",
    )
    _ = second.add_argument("--live", type=Path, required=True)
    _ = second.add_argument("--training", type=Path, required=True)
    _ = second.add_argument("--out", type=Path, required=True)

    releasing = commands.add_parser(
        "release", help="write the Hugging Face dataset folder and its card"
    )
    _ = releasing.add_argument("--rows", type=Path, required=True)
    _ = releasing.add_argument("--joined", type=Path, required=True)
    _ = releasing.add_argument("--out", type=Path, required=True)
    _ = releasing.add_argument(
        "--dev-en",
        type=Path,
        required=True,
        help="the English Spider dev file the extra dev sets are lined up with",
    )
    _ = releasing.add_argument(
        "--dev-extra",
        action="append",
        default=[],
        type=_named_path,
        metavar="LANG=PATH",
        help="a dev set in the Spider dev shape, repeat for each language",
    )
    _add_bird_parsers(commands)

    building = commands.add_parser(
        "build", help="write the v2 training file and its manifest"
    )
    for name in (
        "spider", "spider-joined", "spider-english", "bird", "bird-db", "synsql",
        "synsql-db", "spider-dev", "bird-dev", "out-dir",
    ):  # fmt: skip
        _ = building.add_argument(f"--{name}", type=Path, required=True)
    _ = building.add_argument("--bird-translated", type=Path)
    _ = building.add_argument(
        "--tokenizer", type=Path, help="tokenizer.json of Qwen3.5-4B, else an estimate"
    )
    _ = building.add_argument(
        "--per-language", type=int, help="cap Spider rows per translated language"
    )
    _ = building.add_argument("--synsql-count", type=int, default=10_000)
    _ = building.add_argument("--synsql-prefix", type=int, default=300_000)
    _ = building.add_argument("--seed", type=int, default=0)
    return parser


def _add_bird_parsers(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],  # pyright: ignore[reportPrivateUsage]
) -> None:
    picking = commands.add_parser(
        "bird-select", help="pick the hardest BIRD train questions that run"
    )
    _ = picking.add_argument("--train", type=Path, required=True)
    _ = picking.add_argument("--databases", type=Path, required=True)
    _ = picking.add_argument("--dev", type=Path, required=True)
    _ = picking.add_argument("--out", type=Path, required=True)
    _ = picking.add_argument("--count", type=int, default=1200)
    _ = picking.add_argument("--cap", type=int, default=60)
    _ = picking.add_argument("--seed", type=int, default=0)

    birdjob = commands.add_parser(
        "bird-job", help="write the BIRD question translation upload"
    )
    _ = birdjob.add_argument("--rows", type=Path, required=True)
    _ = birdjob.add_argument("--out", type=Path, required=True)
    _ = birdjob.add_argument("--languages", nargs="+", default=list(LANGUAGES))
    _ = birdjob.add_argument(
        "--first", type=int, help="use only the first N picked rows, for an audit"
    )

    birdjoin = commands.add_parser(
        "bird-join", help="join BIRD translations back and check them"
    )
    _ = birdjoin.add_argument("--rows", type=Path, required=True)
    _ = birdjoin.add_argument("--translated", type=Path, required=True)
    _ = birdjoin.add_argument("--out", type=Path, required=True)
    _ = birdjoin.add_argument("--languages", nargs="+", default=list(LANGUAGES))


def _bird_rows(path: Path) -> list[BirdRow]:
    return [BirdRow(**row) for row in read_jsonl(path)]


def _bird_command(args: argparse.Namespace) -> None:
    if args.command == "bird-select":
        rows, dropped = load_bird(args.train, args.databases, db_ids_of(args.dev))
        picked = select_hard(rows, args.count, args.cap, args.seed)
        write_jsonl(args.out, (asdict(row) for row in picked))
        _report({"runnable": len(rows), "selected": len(picked), "dropped": dropped})
    elif args.command == "bird-job":
        rows = bird_examples(_bird_rows(args.rows)[: args.first])
        write_job(rows, args.out, tuple(args.languages))
    else:
        kept, dropped, missing = join_bird(
            _bird_rows(args.rows), read_jsonl(args.translated), tuple(args.languages)
        )
        write_jsonl(args.out, kept)
        counts = Counter(str(row["language"]) for row in kept)
        _join_table(counts, dropped, missing, tuple(args.languages))


def _build(args: argparse.Namespace) -> None:
    if args.command == "release-v2":
        write_v2(args.live, args.training, args.out)
        return
    fields = {key: value for key, value in vars(args).items() if key != "command"}
    for line in build(Options(**fields)).lines():
        print(line)  # ruff: ignore[print] - the command's output


def main(argv: list[str] | None = None) -> None:
    parser = _parser()
    args = parser.parse_args(argv)
    match args.command:
        case "filter":
            rows = load_train(args.spider)
            names = [name for name, _ in args.test_set]
            repeated = sorted({name for name in names if names.count(name) > 1})
            if repeated:
                parser.error(f"--test-set name given twice: {', '.join(repeated)}")
            test_sets = {name: db_ids_of(path) for name, path in args.test_set}
            check_overlap(rows, test_sets)
            kept, dropped = execution_filter(rows, args.spider, args.timeout)
            write_examples(args.out, kept)
            _report({
                "loaded": len(rows),
                "kept": len(kept),
                "dropped": dropped,
                "checked_test_sets": list(test_sets),
            })
        case "select":
            picked = select(read_examples(args.rows), args.count, args.seed)
            write_examples(args.out, picked)
            _report({"selected": len(picked)})
        case "job":
            write_job(read_examples(args.rows), args.out, tuple(args.languages))
        case "join":
            joined, dropped, missing = join_translations(
                read_examples(args.rows),
                read_jsonl(args.translated),
                tuple(args.languages),
            )
            write_jsonl(args.out, (asdict(row) for row in joined))
            _join_table(
                Counter(row.language for row in joined),
                dropped,
                missing,
                tuple(args.languages),
            )
        case "bird-select" | "bird-job" | "bird-join":
            _bird_command(args)
        case "release":
            names = [name for name, _ in args.dev_extra]
            if len(set(names)) != len(names):
                parser.error("--dev-extra language given twice")
            write_release(
                read_examples(args.rows),
                [Translated(**row) for row in read_jsonl(args.joined)],
                args.dev_en,
                dict(args.dev_extra),
                args.out,
            )
        case "build" | "release-v2":
            _build(args)
        case _:
            export_train(
                read_examples(args.rows),
                [Translated(**row) for row in read_jsonl(args.joined)],
                args.spider,
                args.out_dir,
                args.holdout_dbs,
            )
