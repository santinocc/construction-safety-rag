"""The command line: `csrag`. Only `--version` for now; the commands arrive in later stages."""

import argparse
from collections.abc import Sequence

from construction_safety_rag import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="csrag",
        description="Answers construction safety questions from the OSHA rules, with citations. "
        "Educational only: not legal or safety advice.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Runs the command line and returns the exit code (0 means it went well)."""
    build_parser().parse_args(argv)
    return 0
