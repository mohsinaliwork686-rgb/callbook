"""The command line. Reads arguments and hands over; no logic lives here."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from callbook import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="callbook",
        description="An AI phone receptionist for one small workshop.",
    )
    parser.add_argument("--version", action="version", version=f"callbook {__version__}")
    parser.add_subparsers(dest="command", metavar="command")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    return 0
