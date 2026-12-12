"""The command line: `csrag`. The commands arrive stage by stage."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from construction_safety_rag import __version__, ecfr
from construction_safety_rag.parser import load_sections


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

    sections = commands.add_parser("sections", help="list the sections, or print one of them")
    sections.add_argument("section", nargs="?", help="a section to print, such as 1926.501")
    sections.add_argument(
        "--date", default=ecfr.ECFR_DATE, help="the date of the text (default: %(default)s)"
    )
    sections.add_argument(
        "--directory", type=Path, default=Path("data/ecfr"), help="where the text was saved"
    )
    return parser


def run_fetch(date: str, directory: Path) -> int:
    with ecfr.make_client() as client:
        for path in ecfr.fetch_all(client, directory, date):
            print(f"saved {path}")
    return 0


def run_sections(section: str | None, date: str, directory: Path) -> int:
    sections = load_sections(directory, date)
    if section is None:
        for found in sections:
            print(f"{found.id}  {found.heading}  ({len(found.paragraphs)} paragraphs)")
        return 0
    for found in sections:
        if found.id == section:
            for paragraph in found.paragraphs:
                print(f"{paragraph.path}  {paragraph.text}")
            return 0
    print(f"no section {section!r}: run `csrag sections` to see the list", file=sys.stderr)
    return 1


def main(argv: Sequence[str] | None = None) -> int:
    """Runs the command line and returns the exit code (0 means it went well)."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "fetch":
        return run_fetch(args.date, args.directory)
    if args.command == "sections":
        return run_sections(args.section, args.date, args.directory)
    parser.print_help()
    return 0
