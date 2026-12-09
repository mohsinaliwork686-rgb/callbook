"""Text-mode calls for the command line: a scripted demo call, or talking to Claude by typing.
The same engine, tools, store and call log as the voice calls; only the ears and mouth differ."""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import threading
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TextIO

from callbook.brain import Conversation, Event, Say, ToolRan, TurnEnded
from callbook.business import load_business
from callbook.calls import CallLog, money
from callbook.claude import ClaudeLLM, claude_client, has_credentials
from callbook.clock import SystemClock
from callbook.config import Settings
from callbook.llm import LLM
from callbook.scripts import (
    CallScript,
    ScriptError,
    ScriptRun,
    demo_script,
    load_script,
    run_script,
)
from callbook.store import BookingStore

NO_CREDENTIALS = (
    "callbook chat talks to Claude and needs ANTHROPIC_API_KEY in the environment "
    "(or an `ant auth login` profile).\nTo try it without a key: callbook chat --fake"
)


class TerminalPrinter:
    """Prints a call as it happens: the reply as it streams, tools on their own lines."""

    def __init__(self, out: TextIO) -> None:
        self.out = out
        self.speaking = False

    def greeting(self, text: str) -> None:
        self._line(f"receptionist> {text}")

    def caller(self, text: str) -> None:
        self._finish_line()
        self._line(f"caller> {text}")

    def event(self, event: Event) -> None:
        if isinstance(event, Say):
            text = event.text
            if not self.speaking:
                self.out.write("receptionist> ")
                self.speaking = True
                text = text.lstrip()
            self.out.write(text)
            self.out.flush()
        elif isinstance(event, ToolRan):
            self._finish_line()
            args = json.dumps(event.arguments, ensure_ascii=False)
            verdict = "ok" if event.result.ok else f"refused: {event.result.data.get('error')}"
            self._line(f"    [{event.name} {args} -> {verdict}]")
        elif isinstance(event, TurnEnded):
            self._finish_line()
            if event.handover is not None:
                h = event.handover
                self._line(f"    [putting the call through to {h.to} on {h.phone}: {h.reason}]")

    def note(self, text: str) -> None:
        self._finish_line()
        self._line(f"    [{text}]")

    def _finish_line(self) -> None:
        if self.speaking:
            self.out.write("\n")
            self.speaking = False

    def _line(self, text: str) -> None:
        self.out.write(text + "\n")
        self.out.flush()


def run_fake(script_path: str, settings: Settings, out: TextIO) -> int:
    """Play a scripted call (the bundled demo if no path) through the real engine and tools.

    The diary is a fresh temporary one, so the demo gives the same result every time; the call
    itself goes into the call log like any other."""
    business = load_business(settings.business_path)
    script = demo_script(business) if not script_path else load_script(script_path, business)
    log = CallLog(settings.db_path, SystemClock(business.zone))
    out.write(f"[scripted call: {script.description}]\n\n")
    with tempfile.TemporaryDirectory() as tmp:
        run = asyncio.run(
            run_script(
                script,
                llm=script.fake_llm(),
                business=business,
                store_path=Path(tmp) / "diary.db",
                log=log,
                observer=TerminalPrinter(out),
            )
        )
    out.write(f"\n[call {run.call_id}: {run.outcome}")
    out.write(", the end state matches the script]\n" if run.passed else "]\n")
    for problem in run.problems:
        out.write(f"[problem: {problem}]\n")
    out.write(f"[the model's side is scripted. See the whole call: callbook show {run.call_id}]\n")
    return 0 if run.passed else 1


def run_eval(directory: str, settings: Settings, out: TextIO, *, fake: bool) -> int:
    """Run every scripted call in a folder and check where each one ended up.

    With `fake`, the model's side is each script's own replies, which is how CI runs them; without
    it, the caller's lines go to Claude and the end state is still checked against the store,
    never the wording (plan, section 5i). Each call gets a fresh diary; every call is logged."""
    business = load_business(settings.business_path)
    paths = sorted(Path(directory).glob("*.json"))
    if not paths:
        raise ScriptError(f"no scripted calls (*.json) in {directory}")
    scripts = [load_script(path, business) for path in paths]
    if not fake and not has_credentials():
        print(NO_CREDENTIALS.replace("callbook chat", "callbook eval"), file=sys.stderr)
        return 2
    log = CallLog(settings.db_path, SystemClock(business.zone))

    async def go() -> list[ScriptRun]:
        client = None if fake else claude_client()

        def model_for(script: CallScript) -> LLM:
            if client is None:
                return script.fake_llm()
            return ClaudeLLM(
                client, model=settings.model, effort=settings.effort, thinking=settings.thinking
            )

        runs = []
        for script in scripts:
            with tempfile.TemporaryDirectory() as tmp:
                run = await run_script(
                    script,
                    llm=model_for(script),
                    business=business,
                    store_path=Path(tmp) / "diary.db",
                    log=log,
                )
            verdict = "pass" if run.passed else "FAIL"
            out.write(f"{verdict}  {script.category:<12} {script.id:<36} {run.outcome}\n")
            for problem in run.problems:
                out.write(f"      {problem}\n")
            out.flush()
            runs.append(run)
        return runs

    runs = asyncio.run(go())
    passed = sum(1 for run in runs if run.passed)
    model = "the scripted model replies" if fake else settings.model
    out.write(
        f"\n{passed} of {len(runs)} scripted calls reached the expected end state, with {model}."
        f" Each call is in the log: callbook calls\n"
    )
    return 0 if passed == len(runs) else 1


def run_live(settings: Settings, out: TextIO) -> int:
    """Talk to the receptionist by typing, with Claude behind it."""
    if not has_credentials():
        print(NO_CREDENTIALS, file=sys.stderr)
        return 2
    business = load_business(settings.business_path)
    clock = SystemClock(business.zone)
    log = CallLog(settings.db_path, clock)
    llm = ClaudeLLM(
        claude_client(), model=settings.model, effort=settings.effort, thinking=settings.thinking
    )
    conversation = Conversation(
        business=business,
        store=BookingStore(settings.db_path, business, clock),
        llm=llm,
        recorder=log.start("text"),
        clock=clock,
    )
    out.write("[talking to the receptionist; an empty line or Ctrl-D ends the call]\n\n")

    async def go() -> None:
        await converse(conversation, TerminalPrinter(out), stdin_reader("you> "))

    try:
        asyncio.run(go())
    except KeyboardInterrupt:
        out.write("\n")
    outcome = conversation.finish()
    record = log.get(conversation.recorder.id)
    if record:
        t = record.totals
        out.write(
            f"\n[call {record.id}: {outcome}, {t.model_calls} model calls, "
            f"{money(t.total_cost)}. See it with: callbook show {record.id}]\n"
        )
    return 0


async def converse(
    conversation: Conversation,
    printer: TerminalPrinter,
    read_line: Callable[[], Awaitable[str | None]],
) -> None:
    printer.greeting(conversation.greeting())
    while not conversation.ended:
        line = await read_line()
        if line is None or not line.strip():
            break
        async for event in conversation.turn(line.strip()):
            printer.event(event)


def stdin_reader(prompt: str) -> Callable[[], Awaitable[str | None]]:
    """Read a line without blocking the event loop. The reading thread is a daemon, so Ctrl-C
    doesn't leave the program waiting for Enter."""

    async def read() -> str | None:
        loop = asyncio.get_running_loop()
        done: asyncio.Future[str | None] = loop.create_future()

        def work() -> None:
            try:
                line: str | None = input(prompt)
            except EOFError:
                line = None
            if not loop.is_closed():
                loop.call_soon_threadsafe(_settle, done, line)

        threading.Thread(target=work, daemon=True).start()
        return await done

    return read


def _settle(future: asyncio.Future[str | None], value: str | None) -> None:
    if not future.done():
        future.set_result(value)
