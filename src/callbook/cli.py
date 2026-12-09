"""The command line. Reads arguments and hands over; no logic lives here."""

from __future__ import annotations

import argparse
import dataclasses
import sys
from collections.abc import Sequence
from pathlib import Path

from callbook import __version__
from callbook.business import BusinessFileError, load_business
from callbook.calls import CallLog, describe_call, describe_calls
from callbook.chat import run_eval, run_fake, run_live
from callbook.clock import SystemClock
from callbook.config import Settings, SettingsError
from callbook.scripts import ScriptError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="callbook",
        description="An AI phone receptionist for one small workshop.",
    )
    parser.add_argument("--version", action="version", version=f"callbook {__version__}")
    parser.add_argument("--db", type=Path, help="the bookings and call log file (CALLBOOK_DB)")
    commands = parser.add_subparsers(dest="command", metavar="command")

    chat = commands.add_parser("chat", help="talk to the receptionist in text")
    chat.add_argument(
        "--fake",
        nargs="?",
        const="",
        default=None,
        metavar="SCRIPT",
        help="play a scripted call instead of using Claude (the bundled demo if no file)",
    )

    evaluate = commands.add_parser(
        "eval", help="run the scripted calls and check each one's end state"
    )
    evaluate.add_argument("folder", nargs="?", default="eval/calls")
    evaluate.add_argument(
        "--fake",
        action="store_true",
        help="use each script's own model replies instead of Claude (no key needed)",
    )

    serve = commands.add_parser(
        "serve", help="the browser demo, Twilio's webhook and media stream, and the calls page"
    )
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument(
        "--fake",
        action="store_true",
        help="play the scripted demo call with a silent fake voice (no keys needed)",
    )

    calls = commands.add_parser("calls", help="list recent calls")
    calls.add_argument("--limit", type=int, default=20)

    show = commands.add_parser("show", help="one call: transcript, tools, timings, cost")
    show.add_argument("call_id", help="the call's id, or the start of it")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    try:
        settings = Settings.from_env()
        if args.db is not None:
            settings = dataclasses.replace(settings, db_path=args.db)
        if args.command == "chat":
            if args.fake is not None:
                return run_fake(args.fake, settings, sys.stdout)
            return run_live(settings, sys.stdout)
        if args.command == "eval":
            return run_eval(args.folder, settings, sys.stdout, fake=args.fake)
        if args.command == "serve":
            from callbook.web.server import serve  # the web stack loads only when needed

            return serve(settings, host=args.host, port=args.port, fake=args.fake, out=sys.stdout)
        business = load_business(settings.business_path)
        log = CallLog(settings.db_path, SystemClock(business.zone))
        if args.command == "calls":
            print(describe_calls(log.recent(args.limit)))
            return 0
        record = log.get(args.call_id)
        if record is None:
            print(f"No call {args.call_id!r} in {settings.db_path}.", file=sys.stderr)
            return 1
        print(describe_call(record))
        return 0
    except (SettingsError, BusinessFileError, ScriptError) as exc:
        print(f"callbook: {exc}", file=sys.stderr)
        return 2
