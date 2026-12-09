"""Scripted calls: a fixed moment in time, bookings already in the diary, the caller's lines,
and the end state the call should reach. Optionally, the model's replies too, for the scripted
fake.

The same file serves two purposes. With its replies, it is a demo and a test: the engine, tools
and store run for real while the model's side is fixed. Without them, it is one of the measured
calls: the caller's lines go to the real model and the end state is checked against the store,
never against the wording (plan, section 5i)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import date, datetime, time
from importlib import resources
from itertools import count
from pathlib import Path
from typing import Any, Protocol

from callbook.brain import Conversation, Event
from callbook.business import Business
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


@dataclass(frozen=True)
class Expectation:
    bookings: tuple[ExpectedBooking, ...] | None = None
    cancelled: int | None = None
    messages: int | None = None
    handover: bool | str | None = None  # True/False, or the reason it should have
    outcome: str | None = None


@dataclass(frozen=True)
class ScriptTurn:
    caller: str
    replies: tuple[ScriptedReply, ...] = ()


@dataclass(frozen=True)
class CallScript:
    id: str
    description: str
    now: datetime
    setup: tuple[dict[str, str], ...]
    turns: tuple[ScriptTurn, ...]
    expect: Expectation

    def fake_llm(self, **kw: Any) -> ScriptedLLM:
        """The scripted model: every turn's replies, in order."""
        replies = [reply for turn in self.turns for reply in turn.replies]
        if not replies:
            raise ScriptError(f"{self.id}: has no model replies, so it can't run with the fake")
        return ScriptedLLM.of(replies, **kw)


class CallObserver(Protocol):
    def greeting(self, text: str) -> None: ...
    def caller(self, text: str) -> None: ...
    def event(self, event: Event) -> None: ...


@dataclass
class ScriptRun:
    script: CallScript
    call_id: str
    outcome: str
    problems: list[str] = field(default_factory=list)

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
            )
            for t in data["turns"]
        )
        expect_data = data.get("expect", {})
        bookings = expect_data.get("bookings")
        expect = Expectation(
            bookings=None if bookings is None else tuple(_expected(b) for b in bookings),
            cancelled=expect_data.get("cancelled"),
            messages=expect_data.get("messages"),
            handover=expect_data.get("handover"),
            outcome=expect_data.get("outcome"),
        )
        return CallScript(
            id=str(data["id"]),
            description=str(data.get("description", "")),
            now=now,
            setup=tuple(data.get("setup", [])),
            turns=turns,
            expect=expect,
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ScriptError(f"{source}: {exc!r}") from exc


def _reply(data: dict[str, Any]) -> ScriptedReply:
    calls = tuple(ToolCall(str(c["name"]), dict(c["input"])) for c in data.get("tools", []))
    return ScriptedReply(text=str(data.get("say", "")), tool_calls=calls)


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
) -> ScriptRun:
    """Play the caller's lines through a real conversation and check where it ended up.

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
    for turn in script.turns:
        if conversation.ended:
            break
        if observer:
            observer.caller(turn.caller)
        async for event in conversation.turn(turn.caller):
            if observer:
                observer.event(event)
    outcome = conversation.finish()
    problems = check(script.expect, store, outcome, conversation)
    return ScriptRun(script, conversation.recorder.id, outcome, problems)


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
        for missing in sorted(wanted - _loose(found, wanted), key=ExpectedBooking.describe):
            problems.append(f"expected booking not found: {missing.describe()}")
        for extra in sorted(_loose(found, wanted, invert=True), key=ExpectedBooking.describe):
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
    if expect.outcome is not None and outcome != expect.outcome:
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
