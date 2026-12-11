"""The command line. Reads arguments and hands over; no logic lives here."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from callbook import __version__
from callbook.business import BusinessFileError, load_business
from callbook.calls import CallLog, describe_call, describe_calls
from callbook.chat import run_fake, run_live
from callbook.clock import SystemClock
from callbook.config import Settings, SettingsError
from callbook.recording import RECORDED
from callbook.results import RESULTS, describe_run, latest_results, markdown
from callbook.scripts import ScriptError, load_scripts, pick_scripts
from callbook.spend import NoPrice
from callbook.voices import AUDIO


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
    _paid(evaluate, "just this scripted call, by its id (repeatable); the results are a sample")
    evaluate.add_argument(
        "--max-claude",
        type=float,
        default=0.50,
        metavar="USD",
        help="stop before any model call that could take Claude's spend past this (0.50)",
    )
    evaluate.add_argument(
        "--voice",
        action="store_true",
        help="by voice, in real time: Deepgram's speech-to-text, Claude and Aura (needs both keys)",
    )
    evaluate.add_argument("--channel", choices=("browser", "phone"), default="browser")
    evaluate.add_argument(
        "--max-deepgram",
        type=float,
        default=2.00,
        metavar="USD",
        help="with --voice: stop before any audio or speech that would pass this (2.00)",
    )
    evaluate.add_argument("--audio", type=Path, default=AUDIO, help="the caller audio (eval/audio)")
    evaluate.add_argument(
        "--record",
        action="append",
        metavar="CALL",
        help="with --voice: also write this call's recording over its replay fixture in "
        "tests/fixtures/recorded (repeatable; every call is recorded in eval/recordings anyway)",
    )
    evaluate.add_argument("--no-record", action="store_true", help="with --voice: record nothing")

    voices = commands.add_parser(
        "voices", help="the callers' lines spoken by Aura once, for the voice runs (costs credit)"
    )
    voices.add_argument("folder", nargs="?", default="eval/calls")
    voices.add_argument("--out", type=Path, default=AUDIO, help="where the audio goes (eval/audio)")
    voices.add_argument("--voice", help="one Aura voice for every caller, instead of two in turn")
    _paid(voices, "just this scripted call's lines, by its id (repeatable)")
    voices.add_argument(
        "--max-deepgram",
        type=float,
        default=0.50,
        metavar="USD",
        help="stop before any line that would take the spend past this (0.50)",
    )

    results = commands.add_parser("results", help="the measured numbers, from eval/results")
    results.add_argument("files", nargs="*", type=Path, help="results files (default: the newest)")
    results.add_argument("--folder", type=Path, default=RESULTS)
    results.add_argument("--markdown", action="store_true", help="as tables for the README")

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


def _paid(parser: argparse.ArgumentParser, only: str) -> None:
    parser.add_argument(
        "--yes", action="store_true", help="spend money: without it, only the estimate is printed"
    )
    parser.add_argument("--only", action="append", metavar="CALL", help=only)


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
            return _eval(args, settings)
        if args.command == "voices":
            from callbook.voices import run_voices

            business = load_business(settings.business_path)
            scripts = load_scripts(args.folder, business)
            pick_scripts(scripts, args.only)  # an unknown id is an error before anything is sent
            return run_voices(
                scripts,
                args.out,
                api_key=settings.deepgram_api_key,
                yes=args.yes,
                only=args.only,
                voice=args.voice,
                max_deepgram=args.max_deepgram,
                out=sys.stdout,
                err=sys.stderr,
                today=date.today(),
            )
        if args.command == "results":
            return _results(args)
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
    except (SettingsError, BusinessFileError, ScriptError, NoPrice) as exc:
        print(f"callbook: {exc}", file=sys.stderr)
        return 2


def _eval(args: argparse.Namespace, settings: Settings) -> int:
    from callbook.evals import RECORDINGS, VoiceRunOptions, run_text_eval, run_voice_eval

    business = load_business(settings.business_path)
    scripts = pick_scripts(load_scripts(args.folder, business), args.only)
    sample = bool(args.only)
    if not args.voice:
        return run_text_eval(
            scripts,
            settings,
            business,
            sys.stdout,
            fake=args.fake,
            yes=args.yes,
            sample=sample,
            max_claude=args.max_claude,
        )
    if args.fake:
        raise ScriptError(
            "the voice run is for the live services; for a call with no keys, try "
            "callbook serve --fake"
        )
    options = VoiceRunOptions(
        channel=args.channel,
        audio=args.audio,
        record=() if args.no_record else tuple(args.record or ()),
        record_to=RECORDED,
        recordings=None if args.no_record else RECORDINGS,
        max_call_seconds=settings.max_call_seconds,
    )
    return run_voice_eval(
        scripts,
        settings,
        business,
        sys.stdout,
        yes=args.yes,
        sample=sample,
        max_claude=args.max_claude,
        max_deepgram=args.max_deepgram,
        options=options,
    )


def _results(args: argparse.Namespace) -> int:
    paths = list(args.files) or latest_results(args.folder)
    if not paths:
        print(
            f"No results in {args.folder} yet: they come from callbook eval --yes and "
            "callbook eval --voice --yes.",
            file=sys.stderr,
        )
        return 1
    blocks = []
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        blocks.append("\n".join(markdown(data) if args.markdown else describe_run(data, path)))
    print("\n\n".join(blocks))
    return 0
