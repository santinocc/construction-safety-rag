"""The command line: `csrag`. The commands arrive stage by stage."""

import argparse
from collections.abc import Sequence
from pathlib import Path

from construction_safety_rag import __version__, ecfr


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="csrag",
        description="Answers construction safety questions from the OSHA rules, with citations. "
        "Educational only: not legal or safety advice.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command")

    fetch = commands.add_parser(
        "fetch", help="download the regulations from the eCFR (the saved copy is in data/ecfr)"
    )
    fetch.add_argument(
        "--date", default=ecfr.ECFR_DATE, help="the date of the text (default: %(default)s)"
    )
    fetch.add_argument("--directory", type=Path, default=Path("data/ecfr"), help="where to save it")
    return parser


def run_fetch(date: str, directory: Path) -> int:
    with ecfr.make_client() as client:
        for path in ecfr.fetch_all(client, directory, date):
            print(f"saved {path}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Runs the command line and returns the exit code (0 means it went well)."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "fetch":
        return run_fetch(args.date, args.directory)
    parser.print_help()
    return 0
