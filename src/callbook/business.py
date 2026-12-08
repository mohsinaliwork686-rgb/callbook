"""The business: who it is, when it's open, what the workshop does, and the notes the
receptionist answers from. Loaded from a TOML file. The rules for when a job can start live
here too, so the booking store and the tools apply the same ones."""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from importlib import resources
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
# Bench time is counted in quarter hours (store.py keeps one row per quarter hour booked).
UNIT_MINUTES = 15


class Refused(Exception):
    """Something the rules don't allow. The reason is written to be said to the caller as is."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class BusinessFileError(ValueError):
    """The business file is missing something or has a value that can't be right."""


@dataclass(frozen=True)
class Service:
    id: str
    name: str
    minutes: int
    price: int
    about: str

    @property
    def price_text(self) -> str:
        return f"£{self.price}"

    @property
    def duration_text(self) -> str:
        return duration_text(self.minutes)


@dataclass(frozen=True)
class OpeningHours:
    opens: time
    closes: time


@dataclass(frozen=True)
class WorkshopRules:
    benches: int
    start_every_minutes: int
    min_notice_minutes: int
    days_ahead: int
    change_notice_minutes: int


@dataclass(frozen=True)
class Note:
    topic: str
    text: str


@dataclass(frozen=True)
class Business:
    name: str
    kind: str
    address: str
    phone: str
    email: str
    zone: ZoneInfo
    greeting: str
    handover_to: str
    handover_phone: str
    hours: tuple[OpeningHours | None, ...]  # Monday first; None means closed that weekday
    closures: Mapping[date, str]
    services: tuple[Service, ...]
    rules: WorkshopRules
    notes: tuple[Note, ...]

    # ------------------------------------------------------------------ looking things up

    def service(self, key: str) -> Service | None:
        """A service by its id or its name, ignoring case, spaces and hyphens."""
        wanted = _squash(key)
        for service in self.services:
            if wanted in (_squash(service.id), _squash(service.name)):
                return service
        return None

    def today(self, now: datetime) -> date:
        return now.astimezone(self.zone).date()

    def at(self, day: date, start: time) -> datetime:
        return datetime.combine(day, start, tzinfo=self.zone)

    def hours_on(self, day: date) -> OpeningHours | None:
        if day in self.closures:
            return None
        return self.hours[day.weekday()]

    def is_open(self, at: datetime) -> bool:
        local = at.astimezone(self.zone)
        hours = self.hours_on(local.date())
        return hours is not None and hours.opens <= local.time() < hours.closes

    def next_opening(self, after: datetime) -> datetime | None:
        """When the shop next opens after a moment it is closed, within the next 30 days."""
        local = after.astimezone(self.zone)
        for offset in range(31):
            day = local.date() + timedelta(days=offset)
            hours = self.hours_on(day)
            if hours is None:
                continue
            opens = self.at(day, hours.opens)
            if opens > local:
                return opens
        return None

    # ------------------------------------------------------------------ booking rules

    def last_bookable_day(self, now: datetime) -> date:
        return self.today(now) + timedelta(days=self.rules.days_ahead)

    def check_day(self, day: date, now: datetime) -> None:
        """Refuse a day that has passed, is too far ahead, or is a closed day."""
        today = self.today(now)
        if day < today:
            raise Refused(f"That date has passed. Today is {format_day(today, year=True)}.")
        last = self.last_bookable_day(now)
        if day > last:
            raise Refused(
                f"Bookings can be made up to {self.rules.days_ahead} days ahead, "
                f"so up to {format_day(last, year=True)}."
            )
        if day in self.closures:
            raise Refused(f"The workshop is closed on {format_day(day)} ({self.closures[day]}).")
        if self.hours[day.weekday()] is None:
            raise Refused(f"The workshop is closed on {WEEKDAYS[day.weekday()].capitalize()}s.")

    def latest_start(self, service: Service, day: date) -> time | None:
        """The latest start on the grid that still finishes by closing, or None if none does."""
        hours = self.hours_on(day)
        if hours is None:
            return None
        step = self.rules.start_every_minutes
        closes = _minutes(hours.closes)
        latest = (closes - service.minutes) // step * step
        if latest < _minutes(hours.opens):
            return None
        return _time(latest)

    def check_start(self, service: Service, day: date, start: time, now: datetime) -> None:
        """Refuse a start time the rules don't allow. Assumes check_day has passed."""
        step = self.rules.start_every_minutes
        if start.second or start.microsecond or _minutes(start) % step:
            raise Refused(f"Appointments start {_grid_words(step)}.")
        hours = self.hours_on(day)
        if hours is None:  # check_day refuses these first; kept so this can't pass a closed day
            raise Refused(f"The workshop is closed on {format_day(day)}.")
        weekday = WEEKDAYS[day.weekday()].capitalize()
        if start < hours.opens:
            raise Refused(f"On {weekday} the workshop opens at {hours.opens:%H:%M}.")
        if _minutes(start) + service.minutes > _minutes(hours.closes):
            latest = self.latest_start(service, day)
            if latest is None:
                raise Refused(
                    f"{service.name} takes {service.duration_text}, which doesn't fit into "
                    f"{weekday}'s opening hours."
                )
            raise Refused(
                f"{service.name} takes {service.duration_text}, so the latest start on "
                f"{weekday} is {latest:%H:%M}."
            )
        starts_at = self.at(day, start)
        if starts_at <= now:
            raise Refused("That time has already passed.")
        notice = timedelta(minutes=self.rules.min_notice_minutes)
        if starts_at < now + notice:
            earliest = self._earliest_start(day, now + notice)
            when = f" The earliest start today is {earliest:%H:%M}." if earliest else ""
            raise Refused(
                f"Bookings need at least {self.rules.min_notice_minutes} minutes' notice.{when}"
            )

    def candidate_starts(self, service: Service, day: date, now: datetime) -> list[time]:
        """Every start the rules allow on a day, ignoring what is already booked."""
        try:
            self.check_day(day, now)
        except Refused:
            return []
        hours = self.hours_on(day)
        latest = self.latest_start(service, day)
        if hours is None or latest is None:
            return []
        step = self.rules.start_every_minutes
        first = -(-_minutes(hours.opens) // step) * step
        earliest = now + timedelta(minutes=self.rules.min_notice_minutes)
        return [
            _time(m)
            for m in range(first, _minutes(latest) + 1, step)
            if self.at(day, _time(m)) >= earliest
        ]

    def _earliest_start(self, day: date, not_before: datetime) -> time | None:
        hours = self.hours_on(day)
        if hours is None:
            return None
        step = self.rules.start_every_minutes
        for m in range(_minutes(hours.opens), _minutes(hours.closes), step):
            if self.at(day, _time(m)) >= not_before:
                return _time(m)
        return None

    # ------------------------------------------------------------------ the notes as text

    def notes_text(self) -> str:
        """Everything the receptionist may say, as plain text for the system prompt."""
        lines = [
            f"{self.name}, a {self.kind}.",
            f"Address: {self.address}. Phone: {self.phone}. Email: {self.email}.",
            "",
            "Opening hours:",
        ]
        for days, hours in _group_hours(self.hours):
            when = f"{hours.opens:%H:%M} to {hours.closes:%H:%M}" if hours else "closed"
            lines.append(f"- {days}: {when}")
        if self.closures:
            lines.append("Closed all day on:")
            for day in sorted(self.closures):
                lines.append(f"- {format_day(day, year=True)} ({self.closures[day]})")
        lines += ["", "Workshop services (bench time, price):"]
        for s in self.services:
            lines.append(f"- {s.name}: {s.duration_text}, {s.price_text}. {s.about}")
        rules = self.rules
        lines += [
            "",
            f"Workshop appointments start {_grid_words(rules.start_every_minutes)} and must "
            f"finish by closing time. They need at least {rules.min_notice_minutes} minutes' "
            f"notice and can be booked up to {rules.days_ahead} days ahead.",
        ]
        for note in self.notes:
            lines += ["", f"{note.topic}:", note.text]
        return "\n".join(lines)


# ---------------------------------------------------------------------- words


def format_day(day: date, *, year: bool = False) -> str:
    """'Thursday 10 December', or 'Thursday 10 December 2026'."""
    text = f"{day:%A} {day.day} {day:%B}"
    return f"{text} {day.year}" if year else text


def duration_text(minutes: int) -> str:
    """'45 minutes', '1 hour', '2 hours 30 minutes'."""
    hours, rest = divmod(minutes, 60)
    parts = []
    if hours:
        parts.append(f"{hours} hour{'s' if hours > 1 else ''}")
    if rest:
        parts.append(f"{rest} minutes")
    return " ".join(parts) or "0 minutes"


def _grid_words(step: int) -> str:
    if step == 60:
        return "on the hour"
    if step == 30:
        return "on the hour or half hour"
    return f"every {step} minutes"


def _group_hours(hours: tuple[OpeningHours | None, ...]) -> list[tuple[str, OpeningHours | None]]:
    groups: list[tuple[int, int, OpeningHours | None]] = []
    for i, h in enumerate(hours):
        if groups and groups[-1][2] == h:
            groups[-1] = (groups[-1][0], i, h)
        else:
            groups.append((i, i, h))
    out = []
    for first, last, h in groups:
        name = WEEKDAYS[first].capitalize()
        if last > first:
            name += f" to {WEEKDAYS[last].capitalize()}"
        out.append((name, h))
    return out


def _squash(text: str) -> str:
    return "".join(ch for ch in text.lower() if ch.isalnum())


def _minutes(t: time) -> int:
    return t.hour * 60 + t.minute


def _time(minutes: int) -> time:
    return time(minutes // 60, minutes % 60)


# ---------------------------------------------------------------------- loading


def load_business(path: Path | str | None = None) -> Business:
    """Read a business file. With no path, the bundled Quillbrook Cycles notes."""
    if path is None or str(path) == "":
        text = resources.files("callbook").joinpath("data/quillbrook.toml").read_text("utf-8")
        source = "quillbrook.toml"
    else:
        text = Path(path).read_text(encoding="utf-8")
        source = str(path)
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise BusinessFileError(f"{source}: {exc}") from exc
    try:
        return _parse(data)
    except BusinessFileError as exc:
        raise BusinessFileError(f"{source}: {exc}") from exc


def _parse(data: dict[str, Any]) -> Business:
    info = _table(data, "business")
    try:
        zone = ZoneInfo(_text(info, "timezone"))
    except ZoneInfoNotFoundError as exc:
        raise BusinessFileError(f"unknown timezone {info.get('timezone')!r}") from exc

    hours_table = _table(data, "hours")
    hours = tuple(_parse_hours(day, hours_table.get(day, "closed")) for day in WEEKDAYS)
    if all(h is None for h in hours):
        raise BusinessFileError("[hours] has no open day")

    closures: dict[date, str] = {}
    for entry in data.get("closed", []):
        try:
            day = date.fromisoformat(str(entry["date"]))
        except (KeyError, ValueError) as exc:
            raise BusinessFileError(f"[[closed]] needs a date like 2026-12-25: {entry}") from exc
        closures[day] = str(entry.get("reason", "closed"))

    workshop = _table(data, "workshop")
    rules = WorkshopRules(
        benches=_int(workshop, "benches", minimum=1),
        start_every_minutes=_int(workshop, "start_every_minutes", minimum=UNIT_MINUTES),
        min_notice_minutes=_int(workshop, "min_notice_minutes", minimum=0),
        days_ahead=_int(workshop, "days_ahead", minimum=1),
        change_notice_minutes=_int(workshop, "change_notice_minutes", minimum=0),
    )
    if rules.start_every_minutes % UNIT_MINUTES:
        raise BusinessFileError(f"start_every_minutes must be a multiple of {UNIT_MINUTES}")

    services: list[Service] = []
    for entry in data.get("services", []):
        service = Service(
            id=_text(entry, "id"),
            name=_text(entry, "name"),
            minutes=_int(entry, "minutes", minimum=UNIT_MINUTES),
            price=_int(entry, "price", minimum=0),
            about=str(entry.get("about", "")),
        )
        if service.minutes % UNIT_MINUTES:
            raise BusinessFileError(
                f"service {service.id!r}: minutes must be a multiple of {UNIT_MINUTES}"
            )
        if any(_squash(s.id) == _squash(service.id) for s in services):
            raise BusinessFileError(f"service id {service.id!r} appears twice")
        services.append(service)
    if not services:
        raise BusinessFileError("no [[services]]")

    notes = tuple(Note(_text(n, "topic"), _text(n, "text")) for n in data.get("notes", []))
    return Business(
        name=_text(info, "name"),
        kind=_text(info, "kind"),
        address=_text(info, "address"),
        phone=_text(info, "phone"),
        email=_text(info, "email"),
        zone=zone,
        greeting=_text(info, "greeting"),
        handover_to=_text(info, "handover_to"),
        handover_phone=_text(info, "handover_phone"),
        hours=hours,
        closures=closures,
        services=tuple(services),
        rules=rules,
        notes=notes,
    )


def _parse_hours(day: str, value: object) -> OpeningHours | None:
    text = str(value).strip().lower()
    if text == "closed":
        return None
    try:
        opens_text, closes_text = text.split("-")
        opens = time.fromisoformat(opens_text.strip())
        closes = time.fromisoformat(closes_text.strip())
    except ValueError as exc:
        raise BusinessFileError(f"[hours] {day} should look like 09:00-18:00: {value!r}") from exc
    if closes <= opens:
        raise BusinessFileError(f"[hours] {day} closes before it opens: {value!r}")
    return OpeningHours(opens, closes)


def _table(data: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = data.get(key)
    if not isinstance(value, Mapping):
        raise BusinessFileError(f"missing [{key}]")
    return value


def _text(data: Mapping[str, Any], key: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise BusinessFileError(f"missing {key!r}")
    return value.strip()


def _int(data: Mapping[str, Any], key: str, *, minimum: int) -> int:
    value = data.get(key)
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise BusinessFileError(f"{key!r} must be a whole number of at least {minimum}")
    return value
