"""The seven tools the model can ask for: their schemas, a check of every argument, and running
them against the store.

The schemas are strict, so the API keeps Claude's arguments to them, but every argument is
checked again here: a fake or another model isn't held to the schema, and the schema can't know
the calendar. A refusal comes back as an error result whose reason the model can say to the
caller as it is (plan, section 5d).

A booking needs the caller's surname spelled, letter by letter, and that spelling said on the
call: by the caller, or by the receptionist with the caller answering after it and not turning it
down. Speech-to-text gets names wrong more than anything else (5 of the 15 names on Thursday's
voice run), and two of those bookings went into the diary under the misheard name. It hears
single letters far better than names, so once the caller has spelled the surname, their latest
spelling of it is the one that books: a read-back spelled from a misheard word doesn't."""

from __future__ import annotations

import difflib
import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date, time, timedelta
from typing import Any

from anthropic.types import ToolParam

from callbook.business import Business, Refused, Service, format_day
from callbook.store import Booking, BookingStore, SlotTaken, TooLate, format_phone, normalize_phone

HANDOVER_REASONS = (
    "asked for a person",
    "complaint",
    "emergency",
    "not covered by the notes",
    "other",
)

# Reasons for a hand-over that come from what the receptionist made of the caller's words, not
# from the caller asking: refused while those words stop partway.
UNHEARD_REASONS = ("not covered by the notes", "other")

_PLACEHOLDER_NAMES = {
    "",
    "unknown",
    "caller",
    "the caller",
    "customer",
    "the customer",
    "anonymous",
    "n/a",
    "na",
    "none",
    "no name",
    "not given",
    "not provided",
    "name",
}
_TIME = re.compile(r"([01]?\d|2[0-3]):([0-5]\d)")
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_REFERENCE = re.compile(r"(?:QB)?[\s-]*(\d{5})")
_WORD = re.compile(r"[A-Za-z]+")
# A word with its apostrophes ("it's" isn't "it" and a letter S), or a number.
_TOKEN = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)*|\d+")
# A line that turns a read-back down: "No, ...", "Not quite", "That's not right".
_DENIAL = re.compile(
    r"^\W*(no|nope|not|wrong|incorrect|(that|it)(?:'s| is) not|that isn't)\b", re.I
)
SAME_NAME = 0.5  # how alike two spellings must be (difflib's ratio) to be of the same name

SPELL_IT_FIRST = (
    "The caller hasn't confirmed how their surname is spelled. Spell it back to them letter by "
    "letter, or ask them to spell it, and book once they've said it's right."
)

# What has been said on the call, in order: ("caller" or "receptionist", the words).
Spoken = Sequence[tuple[str, str]]


class ToolRefusal(Exception):
    def __init__(self, reason: str, **extra: Any) -> None:
        super().__init__(reason)
        self.reason = reason
        self.extra = extra


@dataclass(frozen=True)
class ToolResult:
    ok: bool
    data: dict[str, Any]

    def to_json(self) -> str:
        return json.dumps(self.data, ensure_ascii=False)


@dataclass(frozen=True)
class HandOver:
    reason: str
    summary: str
    to: str
    phone: str


@dataclass
class Toolbox:
    """The tools for one call. Remembers a requested hand-over and what was done."""

    store: BookingStore
    call_id: str | None = None
    # What has been said on the call so far, for the spelling check; off only to replay a call
    # recorded before the check existed.
    spoken: Callable[[], Spoken] = list
    confirm_spelling: bool = True
    handover: HandOver | None = None
    done: list[str] = field(default_factory=list)

    @property
    def business(self) -> Business:
        return self.store.business

    def schemas(self) -> list[ToolParam]:
        return tool_schemas([s.id for s in self.store.business.services])

    def run(self, name: str, arguments: object) -> ToolResult:
        handler = getattr(self, f"_tool_{name}", None)
        if handler is None:
            return ToolResult(False, {"error": f"There's no tool called {name!r}."})
        if not isinstance(arguments, dict):
            return ToolResult(False, {"error": "The arguments must be a JSON object."})
        try:
            data: dict[str, Any] = handler(_Args(arguments))
        except ToolRefusal as refusal:
            return ToolResult(False, {"error": refusal.reason, **refusal.extra})
        except TooLate as refusal:
            return ToolResult(
                False,
                {"error": refusal.reason + " Offer to take a message for the workshop instead."},
            )
        except SlotTaken as refusal:
            return ToolResult(
                False,
                {
                    "error": refusal.reason,
                    "free_times": [f"{t:%H:%M}" for t in refusal.alternatives],
                },
            )
        except Refused as refusal:
            return ToolResult(False, {"error": refusal.reason})
        return ToolResult(True, data)

    # ------------------------------------------------------------------ the tools

    def _tool_find_slots(self, args: _Args) -> dict[str, Any]:
        service = self._service(args.text("service"))
        day = self._day(args.text("date"))
        after = self._time(args.optional_text("after"), field_name="'after' time")
        args.no_others()
        now = self.store.clock.now()
        try:
            self.business.check_day(day, now)
        except Refused as refused:
            raise ToolRefusal(refused.reason, **self._next_free(service, day)) from None
        free = self.store.free_starts(service, day, after=after)
        data: dict[str, Any] = {
            "service": service.name,
            "takes": service.duration_text,
            "price": service.price_text,
            "date": day.isoformat(),
            "day": format_day(day),
            "free_times": [f"{t:%H:%M}" for t in free],
        }
        if not free:
            data.update(self._next_free(service, day))
        return data

    def _tool_book_appointment(self, args: _Args) -> dict[str, Any]:
        service = self._service(args.text("service"))
        day = self._day(args.text("date"))
        start = self._required_time(args.text("time"))
        name = self._name(args.text("name"))
        phone = self._phone(args.text("phone"))
        note = args.optional_text("note") or ""
        spelled = args.optional_text("surname_spelled")
        args.no_others()
        # The day and time first: if they won't do, the read-back has to be done again anyway.
        now = self.store.clock.now()
        self.business.check_day(day, now)
        self.business.check_start(service, day, start, now)
        if self.confirm_spelling and start in self.store.free_starts(service, day):
            self._check_spelling(name, spelled)
        booking = self.store.book(
            service, day, start, name=name, phone=phone, note=note, call_id=self.call_id
        )
        self.done.append(f"booked {booking.reference}")
        return {
            "booked": True,
            **self._describe(booking, service),
            "confirmation_text": f"will be sent to {format_phone(booking.phone)}",
        }

    def _tool_find_booking(self, args: _Args) -> dict[str, Any]:
        phone = self._phone(args.text("phone"))
        args.no_others()
        found = self.store.find(phone)
        now = self.store.clock.now()
        minutes = self.business.rules.change_notice_minutes
        notice = timedelta(minutes=minutes)
        hours = f"{minutes // 60} hours" if minutes % 60 == 0 else f"{minutes} minutes"
        bookings = []
        for booking in found[:5]:
            described = self._describe(booking, self._service_of(booking))
            starts = self.business.at(booking.day, booking.start)
            if starts - now < notice:
                described["can_change_by_phone"] = False
                described["why"] = (
                    f"It starts in less than {hours}, so it can't be moved or cancelled now. "
                    "Don't offer new times: offer to take a message for the shop."
                )
            else:
                described["can_change_by_phone"] = True
            bookings.append(described)
        data: dict[str, Any] = {"bookings": bookings}
        if not found:
            data["note"] = f"No upcoming bookings for {format_phone(phone)}."
        return data

    def _tool_move_appointment(self, args: _Args) -> dict[str, Any]:
        reference = self._reference(args.text("reference"))
        phone = self._phone(args.text("phone"))
        day = self._day(args.text("date"))
        start = self._required_time(args.text("time"))
        args.no_others()
        booking = self.store.move(reference, phone, day, start)
        self.done.append(f"moved {booking.reference}")
        return {"moved": True, **self._describe(booking, self._service_of(booking))}

    def _tool_cancel_appointment(self, args: _Args) -> dict[str, Any]:
        reference = self._reference(args.text("reference"))
        phone = self._phone(args.text("phone"))
        args.no_others()
        booking = self.store.cancel(reference, phone)
        self.done.append(f"cancelled {booking.reference}")
        return {"cancelled": True, **self._describe(booking, self._service_of(booking))}

    def _tool_take_message(self, args: _Args) -> dict[str, Any]:
        name = self._name(args.text("name"))
        phone = self._phone(args.text("phone"))
        text = args.text("message").strip()
        args.no_others()
        if not text:
            raise ToolRefusal("The message is empty. Ask the caller what they'd like to say.")
        if len(text) > 1000:
            raise ToolRefusal("The message is too long. Keep it to the main points.")
        message = self.store.take_message(name, phone, text, call_id=self.call_id)
        self.done.append(f"message {message.id}")
        return {
            "message_taken": True,
            "message_id": message.id,
            "for": "the workshop",
            "call_back_on": format_phone(message.phone),
        }

    def _tool_transfer_to_person(self, args: _Args) -> dict[str, Any]:
        reason = args.text("reason").strip().lower()
        summary = args.text("summary").strip()
        args.no_others()
        if reason not in HANDOVER_REASONS:
            raise ToolRefusal(f"The reason must be one of: {', '.join(HANDOVER_REASONS)}.")
        if reason in UNHEARD_REASONS:
            last = next((words for who, words in reversed(self.spoken()) if who == "caller"), "")
            if stops_partway(last):
                # 12 December: "That's b o..." (a spelling cut short) was put through as "other".
                raise ToolRefusal(
                    f'The caller\'s last words stop partway ("{_tail(last)}"), so they may not '
                    "have finished. Ask them to go on, or to say it again: words cut off or "
                    "hard to make out are never a reason to put a caller through."
                )
        now = self.store.clock.now()
        business = self.business
        if not business.is_open(now):
            opens = business.next_opening(now)
            when = (
                f" The workshop opens again on {format_day(opens.date())} at {opens:%H:%M}."
                if opens
                else ""
            )
            raise ToolRefusal(
                f"Nobody is in the workshop now.{when} Offer to take a message instead."
            )
        self.handover = HandOver(reason, summary, business.handover_to, business.handover_phone)
        self.done.append(f"handover ({reason})")
        return {
            "transferring": True,
            "to": business.handover_to,
            "next": f"Tell the caller you're putting them through to {business.handover_to} "
            "now, in one short sentence. Don't ask anything else.",
        }

    # ------------------------------------------------------------------ checking arguments

    def _service(self, text: str) -> Service:
        service = self.business.service(text)
        if service is None:
            names = ", ".join(s.name for s in self.business.services)
            raise ToolRefusal(f"There's no service called {text!r}. The services are: {names}.")
        return service

    def _service_of(self, booking: Booking) -> Service:
        service = self.business.service(booking.service)
        if service is None:  # a booking for a service since removed from the notes
            raise ToolRefusal("That booking is for a service the workshop no longer offers.")
        return service

    def _day(self, text: str) -> date:
        text = text.strip()
        try:
            if not _DATE.fullmatch(text):
                raise ValueError(text)
            return date.fromisoformat(text)
        except ValueError:
            raise ToolRefusal("Dates must be YYYY-MM-DD, like 2026-12-10.") from None

    def _time(self, text: str | None, *, field_name: str = "time") -> time | None:
        if text is None or not text.strip():
            return None
        match = _TIME.fullmatch(text.strip())
        if not match:
            raise ToolRefusal(f"The {field_name} must be 24-hour HH:MM, like 14:30.")
        return time(int(match[1]), int(match[2]))

    def _required_time(self, text: str) -> time:
        start = self._time(text)
        if start is None:
            raise ToolRefusal("The time must be 24-hour HH:MM, like 14:30.")
        return start

    def _name(self, text: str) -> str:
        name = " ".join(text.split())
        if name.lower() in _PLACEHOLDER_NAMES or not any(ch.isalpha() for ch in name):
            raise ToolRefusal("I need the caller's name.")
        if len(name) > 80:
            raise ToolRefusal("That name is too long. Ask the caller for their name.")
        return name

    def _check_spelling(self, name: str, spelled: str | None) -> None:
        surname = name.split()[-1]
        if spelled is None or not spelled.strip():
            raise ToolRefusal(SPELL_IT_FIRST)
        letters = spelled_letters(spelled)
        if letters is None:
            raise ToolRefusal(
                "Give surname_spelled letter by letter, like S-M-I-T-H, leaving out "
                "spaces, hyphens and apostrophes."
            )
        if letters != "".join(_WORD.findall(surname)).upper():
            raise ToolRefusal(
                f"The surname {surname!r} isn't spelled {spelled.strip()}. Check the spelling with "
                "the caller, and book the name spelled the way they confirm."
            )
        said = list(self.spoken())
        others = {"".join(_WORD.findall(word)).upper() for word in name.split()[:-1]}
        theirs = caller_spelling(said, letters, besides=others)
        if theirs is not None and theirs != letters:
            raise ToolRefusal(
                f"The caller spelled the surname {'-'.join(theirs)}, not {spelled.strip()}. The "
                "letters a caller spells are the spelling, even where the word you heard is "
                "different: read the name back with exactly their letters, and book it spelled "
                "that way once they say it's right."
            )
        for index, (who, words) in enumerate(said):
            if any(letters in run for run in spelled_runs(words)) and (
                who == "caller" or _accepted(said, index)
            ):
                return
        raise ToolRefusal(SPELL_IT_FIRST)

    def _phone(self, text: str) -> str:
        digits = normalize_phone(text)
        if digits is None:
            raise ToolRefusal(
                "That doesn't look like a UK phone number. Please check it with the caller."
            )
        return digits

    def _reference(self, text: str) -> str:
        match = _REFERENCE.fullmatch(text.strip().upper())
        if not match:
            raise ToolRefusal("Booking references look like QB-12345.")
        return f"QB-{match[1]}"

    def _next_free(self, service: Service, day: date) -> dict[str, Any]:
        after = max(day, self.business.today(self.store.clock.now()) - timedelta(days=1))
        nxt = self.store.next_free_day(service, after)
        if nxt is None:
            return {}
        return {"next_free_day": nxt.isoformat(), "next_free_day_name": format_day(nxt)}

    def _describe(self, booking: Booking, service: Service) -> dict[str, Any]:
        return {
            "reference": booking.reference,
            "reference_spoken": " ".join(booking.reference.replace("-", "")),
            "service": service.name,
            "date": booking.day.isoformat(),
            "day": format_day(booking.day),
            "time": f"{booking.start:%H:%M}",
            "ends": f"{booking.ends:%H:%M}",
            "price": service.price_text,
            "name": booking.name,
            "phone": format_phone(booking.phone),
        }


def caller_spelling(
    said: Spoken, like: str, *, besides: set[str] | frozenset[str] = frozenset()
) -> str | None:
    """The caller's latest spelling of a name like `like`: the last run of letters they said one
    at a time that is near enough to it to be the same name, other than `besides` (the letters
    of their other names). None if they haven't spelled it. On the second live voice run of 12
    December the caller spelled "p e d a l", and the receptionist read back P-E-D-D-L-E from the
    word it heard ("Peddle"); a yes to that read-back would have booked it."""
    latest: str | None = None
    for who, words in said:
        if who != "caller":
            continue
        for run in spelled_runs(words):
            for part in _apart_from(run, besides):
                if difflib.SequenceMatcher(None, part, like).ratio() >= SAME_NAME:
                    latest = part
    return latest


def _apart_from(run: str, besides: set[str] | frozenset[str]) -> list[str]:
    """A run without the spelling of another of the caller's names at its start or end. A comma
    doesn't end a run (speech-to-text puts them between letters too), so "L-E-N-A,
    S-P-R-O-C-K-E-T" is one run, LENASPROCKET: the surname in it is SPROCKET. The text run of 12
    December refused Lena Sprocket's right spelling twice that way. A run that is only another
    name gives nothing."""
    if run in besides:
        return []
    parts = []
    for other in besides:
        if len(other) > 1 and len(run) - len(other) > 1:
            if run.startswith(other):
                parts.append(run[len(other) :])
            if run.endswith(other):
                parts.append(run[: -len(other)])
    return parts or [run]


def _tail(text: str, words: int = 4) -> str:
    """The last few words of a line, to quote."""
    cut = text.split()
    return ("... " if len(cut) > words else "") + " ".join(cut[-words:])


def _accepted(said: Spoken, index: int) -> bool:
    """Whether the caller answered what was said at `index`, and didn't turn it down."""
    answer = next((words for who, words in said[index + 1 :] if who == "caller"), None)
    return answer is not None and not _DENIAL.match(answer)


def spelled_runs(text: str) -> list[str]:
    """Letters said one at a time, each run of them as one string: "S-P-R-O-C-K-E-T", "s p r o
    c k e t" and "C, A, double S, E" all count. A number ends a run, as in "Q B 1 0 0 0 1"."""
    return [run for run, _ in _runs(text)]


def spelled_names(text: str) -> list[str]:
    """The runs of letters that spell something, leaving out those that begin a code with a
    number after them (the QB of a booking reference)."""
    return [run for run, coded in _runs(text) if not coded]


def stops_partway(text: str) -> bool:
    """Whether the caller's words stop partway: they trail off ("That's b o..."), or end on one
    or two letters said on their own, as a spelling cut short does ("the surname is c a"). A
    whole spelling at the end ("B-R-A-K-E") doesn't count."""
    text = text.rstrip()
    if text.endswith(("...", "…")):
        return True
    runs = _runs(text)
    letters = [t for t in _TOKEN.findall(text) if t.upper() != "DOUBLE"]
    ends_spelling = bool(letters) and len(letters[-1]) == 1 and letters[-1].isalpha()
    return ends_spelling and (not runs or len(runs[-1][0]) <= 2)


def _runs(text: str) -> list[tuple[str, bool]]:
    """Each run of letters, and whether a number comes straight after it."""
    runs: list[tuple[str, bool]] = []
    run = ""
    double = False
    for word in _TOKEN.findall(text):
        word = word.upper()
        if word == "DOUBLE":
            double = True
            continue
        if len(word) == 1 and word.isalpha():  # a letter on its own
            run += word * (2 if double else 1)
        else:
            if len(run) > 1:
                runs.append((run, word.isdigit()))
            run = ""
        double = False
    if len(run) > 1:
        runs.append((run, False))
    return runs


def spelled_letters(text: str) -> str | None:
    """The letters of a spelling given letter by letter, or None if it isn't one."""
    words = [w.upper() for w in _WORD.findall(text)]
    if not words or any(len(w) > 1 and w != "DOUBLE" for w in words):
        return None
    runs = spelled_runs(text)  # every word is a letter (or "double"): one run, if any
    return runs[0] if runs else None


class _Args:
    """The model's arguments, read one at a time, so anything left over can be refused."""

    def __init__(self, raw: dict[str, Any]) -> None:
        self.raw = raw
        self.used: set[str] = set()

    def text(self, key: str) -> str:
        self.used.add(key)
        value = self.raw.get(key)
        if value is None:
            raise ToolRefusal(f"Missing {key!r}.")
        if not isinstance(value, str):
            raise ToolRefusal(f"{key!r} must be text.")
        return value

    def optional_text(self, key: str) -> str | None:
        if self.raw.get(key) is None:
            self.used.add(key)
            return None
        return self.text(key)

    def no_others(self) -> None:
        extra = sorted(set(self.raw) - self.used)
        if extra:
            raise ToolRefusal(f"Unexpected argument {extra[0]!r}.")


# ---------------------------------------------------------------------------- schemas


def tool_schemas(service_ids: list[str]) -> list[ToolParam]:
    """The tool definitions sent to the model, in a fixed order so the prompt cache holds."""
    service = {
        "type": "string",
        "enum": service_ids,
        "description": "The workshop service's id, from the business notes.",
    }
    day = {"type": "string", "format": "date", "description": "The date, YYYY-MM-DD."}
    clock = {"type": "string", "description": "24-hour HH:MM, like 14:30."}
    phone = {"type": "string", "description": "The caller's UK phone number."}
    reference = {"type": "string", "description": "The booking reference, like QB-12345."}

    def tool(name: str, description: str, props: dict[str, Any], required: list[str]) -> ToolParam:
        return {
            "name": name,
            "description": description,
            "strict": True,
            "input_schema": {
                "type": "object",
                "properties": props,
                "required": required,
                "additionalProperties": False,
            },
        }

    return [
        tool(
            "find_slots",
            "Free start times for a workshop service on one day. Always use this before offering "
            "a time; never offer a time it didn't return. If the day has nothing free, the result "
            "says the next day that has.",
            {
                "service": service,
                "date": day,
                "after": {**clock, "description": "Only times from this one on, HH:MM."},
            },
            ["service", "date"],
        ),
        tool(
            "book_appointment",
            "Book a workshop appointment. Only after the caller has agreed the service, day and "
            "time, and has said yes to your read-back of their name, with the surname spelled "
            "letter by letter, and phone number.",
            {
                "service": service,
                "date": day,
                "time": clock,
                "name": {"type": "string", "description": "The caller's name."},
                "phone": phone,
                "surname_spelled": {
                    "type": "string",
                    "description": "The surname letter by letter, as confirmed with the caller on "
                    "this call, like S-M-I-T-H. If the caller spelled it, exactly their letters.",
                },
                "note": {"type": "string", "description": "Anything the mechanic should know."},
            },
            ["service", "date", "time", "name", "phone", "surname_spelled"],
        ),
        tool(
            "find_booking",
            "Upcoming bookings made with a phone number, for a caller who wants to move or cancel. "
            "Each booking says whether it can still be changed by phone; if it can't, offer to "
            "take a message instead of new times.",
            {"phone": phone},
            ["phone"],
        ),
        tool(
            "move_appointment",
            "Move a booking to a new day and time. Check the new time with find_slots first.",
            {"reference": reference, "phone": phone, "date": day, "time": clock},
            ["reference", "phone", "date", "time"],
        ),
        tool(
            "cancel_appointment",
            "Cancel a booking, after the caller has confirmed which one.",
            {"reference": reference, "phone": phone},
            ["reference", "phone"],
        ),
        tool(
            "take_message",
            "Leave a message for the workshop to call the caller back.",
            {
                "name": {"type": "string", "description": "The caller's name."},
                "phone": phone,
                "message": {"type": "string", "description": "What the caller wants, briefly."},
            },
            ["name", "phone", "message"],
        ),
        tool(
            "transfer_to_person",
            "Put the caller through to a person at the workshop. Only works while the shop is "
            "open; otherwise take a message.",
            {
                "reason": {"type": "string", "enum": list(HANDOVER_REASONS)},
                "summary": {
                    "type": "string",
                    "description": "One sentence for the person taking the call.",
                },
            },
            ["reason", "summary"],
        ),
    ]
