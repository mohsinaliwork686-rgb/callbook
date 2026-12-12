"""Scripted calls: a fixed moment in time, bookings already in the diary, the caller's lines,
and the end state the call should reach. Optionally, the model's replies too, for the scripted
fake.

The same file serves two purposes. With its replies, it is a demo and a test: the engine, tools
and store run for real while the model's side is fixed. Without them, it is one of the measured
calls: the caller's lines go to the real model and the end state is checked against the store,
never against the wording (plan, section 5i).

Two kinds of caller line need no words: an empty line is a silence (the receptionist's fixed
"are you still there?" lines answer it, as in a voice call), and `interrupt_after_words` on a turn
means the caller talks over that turn's reply once they have heard that many words of it, which
goes through the same `interrupted()` path as barge-in in a voice call. An expected outcome can be
a list when more than one is right: a question the notes don't cover may end in a message or a
hand-over.

A script can also say what the caller knows (`caller`, caller_brain.py): their name, its
spelling, number, reference, bike, what they want and what they'd prefer. A model playing the
caller answers from these when the receptionist asks something the next line doesn't answer."""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from contextlib import aclosing
from dataclasses import dataclass, field
from datetime import date, datetime, time
from importlib import resources
from itertools import count
from pathlib import Path
from typing import Any, Protocol

from callbook.brain import Conversation, Event, Say, TurnEnded
from callbook.business import Business
from callbook.caller_brain import CallerBrain, CallerFacts, FollowUps, hangs_up, parse_facts
from callbook.calls import CallLog
from callbook.clock import FixedClock
from callbook.llm import LLM, ScriptedLLM, ScriptedReply, ToolCall
from callbook.store import BookingStore, normalize_phone


class ScriptError(ValueError):
    """A script file that can't be run as written."""


@dataclass(frozen=True)
class ExpectedBooking:
    service: str
    day: date
    start: time
    name: str
    phone: str

    def describe(self) -> str:
        return f"{self.service} {self.day} {self.start:%H:%M} {self.name} {self.phone}"

    def same_slot(self, other: ExpectedBooking) -> bool:
        """The same booking, whatever the name on it."""
        return (self.service, self.day, self.start, self.phone) == (
            other.service,
            other.day,
            other.start,
            other.phone,
        )


@dataclass(frozen=True)
class Expectation:
    bookings: tuple[ExpectedBooking, ...] | None = None
    cancelled: int | None = None
    messages: int | None = None
    handover: bool | str | None = None  # True/False, or the reason it should have
    outcome: str | tuple[str, ...] | None = None  # one outcome, or any of several


@dataclass(frozen=True)
class ScriptTurn:
    caller: str  # empty: the caller says nothing
    replies: tuple[ScriptedReply, ...] = ()
    interrupt_after_words: int | None = None


@dataclass(frozen=True)
class CallScript:
    id: str
    description: str
    now: datetime
    setup: tuple[dict[str, str], ...]
    turns: tuple[ScriptTurn, ...]
    expect: Expectation
    category: str = ""
    caller: CallerFacts | None = None  # what the caller knows; none for a robocall or silence

    def fake_llm(self, **kw: Any) -> ScriptedLLM:
        """The scripted model: every turn's replies, in order."""
        replies = [reply for turn in self.turns for reply in turn.replies]
        if not replies and any(turn.caller.strip() for turn in self.turns):
            raise ScriptError(f"{self.id}: has no model replies, so it can't run with the fake")
        return ScriptedLLM.of(replies, **kw)


class CallObserver(Protocol):
    def greeting(self, text: str) -> None: ...
    def caller(self, text: str) -> None: ...
    def event(self, event: Event) -> None: ...
    def note(self, text: str) -> None: ...


@dataclass(frozen=True)
class CallerSaid:
    """A line the caller said: the script's (`turn` from 1), or one their model added."""

    text: str
    turn: int | None
    generated: bool = False


@dataclass
class ScriptRun:
    script: CallScript
    call_id: str
    outcome: str
    problems: list[str] = field(default_factory=list)
    lines: list[CallerSaid] = field(default_factory=list)
    asked: int = 0  # times the caller's model was asked what to say

    @property
    def passed(self) -> bool:
        return not self.problems


# ---------------------------------------------------------------------------- loading


def load_script(path: Path | str, business: Business) -> CallScript:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ScriptError(f"{path}: {exc}") from exc
    return parse_script(data, business, source=str(path))


def load_scripts(folder: Path | str, business: Business) -> list[CallScript]:
    """Every scripted call in a folder, in file order."""
    paths = sorted(Path(folder).glob("*.json"))
    if not paths:
        raise ScriptError(f"no scripted calls (*.json) in {folder}")
    return [load_script(path, business) for path in paths]


def pick_scripts(scripts: Sequence[CallScript], only: Sequence[str] | None) -> list[CallScript]:
    """The scripts named in `only` (all of them if it's empty), in file order."""
    if not only:
        return list(scripts)
    known = {s.id for s in scripts}
    unknown = [name for name in only if name not in known]
    if unknown:
        raise ScriptError(f"no scripted call called {', '.join(unknown)}")
    return [s for s in scripts if s.id in only]


def demo_script(business: Business) -> CallScript:
    text = resources.files("callbook").joinpath("data/demo_call.json").read_text("utf-8")
    return parse_script(json.loads(text), business, source="demo_call.json")


def parse_script(data: dict[str, Any], business: Business, *, source: str) -> CallScript:
    try:
        now = datetime.fromisoformat(data["now"])
        if now.tzinfo is None:
            now = now.replace(tzinfo=business.zone)
        turns = tuple(
            ScriptTurn(
                caller=str(t["caller"]),
                replies=tuple(_reply(r) for r in t.get("replies", [])),
                interrupt_after_words=_whole(t.get("interrupt_after_words")),
            )
            for t in data["turns"]
        )
        expect_data = data.get("expect", {})
        bookings = expect_data.get("bookings")
        outcome = expect_data.get("outcome")
        expect = Expectation(
            bookings=None if bookings is None else tuple(_expected(b) for b in bookings),
            cancelled=expect_data.get("cancelled"),
            messages=expect_data.get("messages"),
            handover=expect_data.get("handover"),
            outcome=tuple(str(o) for o in outcome) if isinstance(outcome, list) else outcome,
        )
        return CallScript(
            id=str(data["id"]),
            description=str(data.get("description", "")),
            now=now,
            setup=tuple(data.get("setup", [])),
            turns=turns,
            expect=expect,
            category=str(data.get("category", "")),
            caller=None if data.get("caller") is None else parse_facts(data["caller"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ScriptError(f"{source}: {exc!r}") from exc


def _reply(data: dict[str, Any]) -> ScriptedReply:
    calls = tuple(ToolCall(str(c["name"]), dict(c["input"])) for c in data.get("tools", []))
    return ScriptedReply(text=str(data.get("say", "")), tool_calls=calls)


def _whole(value: object) -> int | None:
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"interrupt_after_words must be a whole number, not {value!r}")
    return value


def _expected(data: dict[str, Any]) -> ExpectedBooking:
    phone = normalize_phone(str(data["phone"]))
    if phone is None:
        raise ValueError(f"not a UK phone number: {data['phone']!r}")
    return ExpectedBooking(
        service=str(data["service"]),
        day=date.fromisoformat(data["date"]),
        start=time.fromisoformat(data["time"]),
        name=" ".join(str(data["name"]).split()),
        phone=phone,
    )


# ---------------------------------------------------------------------------- running


def references() -> Iterator[str]:
    """Booking references in order, QB-10001 first, so a script can name the ones it sets up."""
    return (f"QB-{n}" for n in count(10001))


def prepare_store(
    script: CallScript, business: Business, store_path: Path, clock: FixedClock
) -> BookingStore:
    """A diary at the script's moment, with its setup bookings (QB-10001 first)."""
    numbers = references()
    store = BookingStore(store_path, business, clock, references=lambda: next(numbers))
    for entry in script.setup:
        service = business.service(entry["service"])
        if service is None:
            raise ScriptError(f"{script.id}: unknown service in setup: {entry['service']!r}")
        store.book(
            service,
            date.fromisoformat(entry["date"]),
            time.fromisoformat(entry["time"]),
            name=entry["name"],
            phone=entry["phone"],
        )
    return store


async def run_script(
    script: CallScript,
    *,
    llm: LLM,
    business: Business,
    store_path: Path,
    log: CallLog,
    observer: CallObserver | None = None,
    brain: CallerBrain | None = None,
) -> ScriptRun:
    """Play the caller's lines through a real conversation and check where it ended up. With a
    `brain`, a reply that asks something the next line doesn't answer gets the caller's model's
    answer first (caller_brain.py). A caller with facts hangs up once the receptionist says
    goodbye.

    The store at `store_path` should be new: the script's setup and expectations assume an
    empty diary. The call goes into `log`."""
    clock = FixedClock(script.now)
    store = prepare_store(script, business, store_path, clock)
    conversation = Conversation(
        business=business,
        store=store,
        llm=llm,
        recorder=log.start("text", caller=f"script: {script.id}"),
        clock=clock,
    )
    greeting = conversation.greeting()
    if observer:
        observer.greeting(greeting)
    said: list[tuple[str, str]] = [("receptionist", greeting)]
    lines: list[CallerSaid] = []
    follow = FollowUps(brain, script.caller) if brain is not None else None

    async def say(text: str, interrupt_after_words: int | None) -> tuple[str, bool]:
        """One caller line and the reply to it, or as much of it as was heard."""
        if observer:
            observer.caller(text)
        said.append(("caller", text))
        heard: list[str] = []
        cut = False
        async with aclosing(conversation.turn(text)) as events:
            async for event in events:
                if observer:
                    observer.event(event)
                if isinstance(event, Say):
                    heard.append(event.text)
                    words = "".join(heard).split()
                    if interrupt_after_words is not None and len(words) >= interrupt_after_words:
                        cut = True
                        break
        reply = "".join(heard).strip()
        if cut:
            assert interrupt_after_words is not None
            reply = " ".join(reply.split()[:interrupt_after_words])
            conversation.interrupted(reply)
            if observer:
                observer.note("the caller talks over the receptionist")
        said.append(("receptionist", reply))
        return reply, cut

    turns = script.turns
    for number, turn in enumerate(turns, start=1):
        if conversation.ended or hangs_up(script.caller, said[-1][1]):
            break
        if not turn.caller.strip():
            line = conversation.caller_silent()
            said.append(("receptionist", line))
            if observer:
                observer.note("the caller says nothing")
                observer.event(Say(line))
                observer.event(TurnEnded(line, None, failed=False))
            continue
        lines.append(CallerSaid(turn.caller, number))
        reply, cut = await say(turn.caller, turn.interrupt_after_words)
        following = turns[number] if number < len(turns) else None
        if cut or follow is None or (following is not None and not following.caller.strip()):
            continue  # cut in on, no caller's model, or the script wants a silence next
        while not conversation.ended:
            extra = await follow.answer(said, reply, following.caller if following else None)
            if extra is None:
                break
            if observer:
                observer.note("the caller answers what their next line doesn't")
            lines.append(CallerSaid(extra, None, generated=True))
            reply, _ = await say(extra, None)
    outcome = conversation.finish()
    problems = check(script.expect, store, outcome, conversation)
    asked = follow.asked if follow is not None else 0
    return ScriptRun(script, conversation.recorder.id, outcome, problems, lines, asked)


def check(
    expect: Expectation, store: BookingStore, outcome: str, conversation: Conversation
) -> list[str]:
    """What differs between the call's end state and the expected one. Empty means it passed."""
    problems: list[str] = []
    if expect.bookings is not None:
        found = {
            ExpectedBooking(b.service, b.day, b.start, " ".join(b.name.split()), b.phone)
            for b in store.bookings()
        }
        wanted = set(expect.bookings)
        extras = sorted(_loose(found, wanted, invert=True), key=ExpectedBooking.describe)
        for missing in sorted(wanted - _loose(found, wanted), key=ExpectedBooking.describe):
            # The right booking under another name: a name misheard, or misspelled.
            twin = next((b for b in extras if b.same_slot(missing)), None)
            if twin is not None:
                extras.remove(twin)
                problems.append(
                    f"booked under a misspelled name: {twin.name!r}, not {missing.name!r} "
                    f"({missing.describe()})"
                )
            else:
                problems.append(f"expected booking not found: {missing.describe()}")
        for extra in extras:
            problems.append(f"unexpected booking: {extra.describe()}")
    if expect.cancelled is not None:
        cancelled = sum(1 for b in store.bookings(cancelled=True) if b.status == "cancelled")
        if cancelled != expect.cancelled:
            problems.append(f"expected {expect.cancelled} cancelled, found {cancelled}")
    if expect.messages is not None:
        messages = len(store.messages())
        if messages != expect.messages:
            problems.append(f"expected {expect.messages} messages, found {messages}")
    handover = conversation.tools.handover
    if expect.handover is not None:
        if expect.handover is False and handover is not None:
            problems.append(f"unexpected hand-over ({handover.reason})")
        elif expect.handover is True and handover is None:
            problems.append("expected a hand-over, there was none")
        elif isinstance(expect.handover, str) and (
            handover is None or handover.reason != expect.handover
        ):
            got = handover.reason if handover else "none"
            problems.append(f"expected a hand-over for {expect.handover!r}, got {got}")
    if isinstance(expect.outcome, tuple):
        if outcome not in expect.outcome:
            either = " or ".join(repr(o) for o in expect.outcome)
            problems.append(f"expected outcome {either}, got {outcome!r}")
    elif expect.outcome is not None and outcome != expect.outcome:
        problems.append(f"expected outcome {expect.outcome!r}, got {outcome!r}")
    return problems


def _loose(
    found: set[ExpectedBooking], wanted: set[ExpectedBooking], *, invert: bool = False
) -> set[ExpectedBooking]:
    """Bookings matched with names compared ignoring case. Returns the wanted ones that were
    found, or with invert, the found ones nobody wanted."""

    def key(b: ExpectedBooking) -> tuple[str, date, time, str, str]:
        return (b.service, b.day, b.start, b.name.lower(), b.phone)

    found_keys = {key(b) for b in found}
    wanted_keys = {key(b) for b in wanted}
    if invert:
        return {b for b in found if key(b) not in wanted_keys}
    return {b for b in wanted if key(b) in found_keys}
