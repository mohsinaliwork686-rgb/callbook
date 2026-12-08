"""The workshop diary in SQLite: free start times, bookings that can't clash, messages for the
staff, and the outbox of confirmation texts.

Two things keep a slot from being booked twice (plan, section 4f). Every change runs in a
`BEGIN IMMEDIATE` transaction, so a second booking waits for the first to commit and then sees
it. And every booking writes one row per quarter hour it holds on a bench into `booking_units`,
whose primary key is (day, bench, quarter): an overlap can't be stored at all, even if the "is it
free?" check above it were wrong.

Each operation opens its own connection, so a store can be shared by threads, and any number of
processes can use the same file."""

from __future__ import annotations

import re
import secrets
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path

from callbook.business import UNIT_MINUTES, Business, Refused, Service, format_day
from callbook.clock import Clock

SCHEMA = """
CREATE TABLE IF NOT EXISTS bookings (
    id          INTEGER PRIMARY KEY,
    reference   TEXT NOT NULL UNIQUE,
    service     TEXT NOT NULL,
    day         TEXT NOT NULL,
    start       TEXT NOT NULL,
    minutes     INTEGER NOT NULL,
    bench       INTEGER NOT NULL,
    name        TEXT NOT NULL,
    phone       TEXT NOT NULL,
    note        TEXT NOT NULL DEFAULT '',
    status      TEXT NOT NULL CHECK (status IN ('booked', 'cancelled')),
    call_id     TEXT,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS bookings_by_phone ON bookings (phone, status);

-- One row per quarter hour a booking holds on a bench. The primary key is the guarantee.
CREATE TABLE IF NOT EXISTS booking_units (
    day         TEXT NOT NULL,
    bench       INTEGER NOT NULL,
    quarter     INTEGER NOT NULL,
    booking_id  INTEGER NOT NULL REFERENCES bookings (id),
    PRIMARY KEY (day, bench, quarter)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS messages (
    id          INTEGER PRIMARY KEY,
    name        TEXT NOT NULL,
    phone       TEXT NOT NULL,
    text        TEXT NOT NULL,
    call_id     TEXT,
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS outbox (
    id          INTEGER PRIMARY KEY,
    phone       TEXT NOT NULL,
    kind        TEXT NOT NULL,
    reference   TEXT NOT NULL,
    text        TEXT NOT NULL,
    created_at  TEXT NOT NULL
);
"""


class SlotTaken(Refused):
    """The time is booked on every bench."""

    def __init__(self, reason: str, alternatives: list[time]) -> None:
        super().__init__(reason)
        self.alternatives = alternatives


class NotFound(Refused):
    """No booking matches the reference and phone number."""


class TooLate(Refused):
    """The appointment is too close to move or cancel."""


@dataclass(frozen=True)
class Booking:
    reference: str
    service: str
    day: date
    start: time
    minutes: int
    bench: int
    name: str
    phone: str
    note: str
    status: str
    call_id: str | None

    @property
    def ends(self) -> time:
        total = self.start.hour * 60 + self.start.minute + self.minutes
        return time(total // 60, total % 60)


@dataclass(frozen=True)
class Message:
    id: int
    name: str
    phone: str
    text: str
    call_id: str | None
    created_at: str


@dataclass(frozen=True)
class OutboxText:
    id: int
    phone: str
    kind: str
    reference: str
    text: str


# ---------------------------------------------------------------------------- phone numbers

_PHONE_JUNK = re.compile(r"[\s\-().]")
# Eleven digits, or ten for a few 01 area codes and 0800 numbers. A ten-digit 07 number is a
# mobile with a digit missing, which is exactly the mistake to catch on a phone line.
_UK_PHONE = re.compile(r"0\d{10}|01\d{8}|0800\d{6}")


def normalize_phone(text: str) -> str | None:
    """A UK number as digits starting with 0 ('07700900123'), or None if it isn't one."""
    digits = _PHONE_JUNK.sub("", text.strip())
    if digits.startswith("+44"):
        digits = "0" + digits[3:].removeprefix("0")
    elif digits.startswith("0044"):
        digits = "0" + digits[4:].removeprefix("0")
    return digits if _UK_PHONE.fullmatch(digits) else None


def format_phone(digits: str) -> str:
    """'07700900123' as '07700 900123'."""
    return f"{digits[:5]} {digits[5:]}" if len(digits) > 5 else digits


def random_reference() -> str:
    """QB- and five digits. Digits only: letters like B, D, P and T are misheard on a phone."""
    return f"QB-{secrets.randbelow(100_000):05d}"


# ---------------------------------------------------------------------------- the store


class BookingStore:
    def __init__(
        self,
        path: Path | str,
        business: Business,
        clock: Clock,
        *,
        references: Callable[[], str] = random_reference,
        timeout: float = 15.0,
    ) -> None:
        self.path = Path(path)
        self.business = business
        self.clock = clock
        self.references = references
        self.timeout = timeout
        with self._connection() as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.executescript(SCHEMA)

    # ------------------------------------------------------------------ connections

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=self.timeout, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON")
            yield conn
        finally:
            conn.close()

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        """A transaction holding the write lock from its first statement."""
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            conn.execute("COMMIT")

    # ------------------------------------------------------------------ free times

    def free_starts(
        self, service: Service, day: date, *, after: time | None = None, ignore: str | None = None
    ) -> list[time]:
        """Start times the rules allow and a bench is free for the whole job.

        `ignore` is a booking reference whose own time doesn't count, for moving it."""
        now = self.clock.now()
        candidates = self.business.candidate_starts(service, day, now)
        if after is not None:
            candidates = [t for t in candidates if t >= after]
        if not candidates:
            return []
        with self._connection() as conn:
            taken = self._taken(conn, day, ignore)
        return [t for t in candidates if self._free_bench(taken, _quarters(t, service)) is not None]

    def next_free_day(self, service: Service, after: date) -> date | None:
        """The first day after `after`, within the booking horizon, with a free start."""
        last = self.business.last_bookable_day(self.clock.now())
        day = after + timedelta(days=1)
        while day <= last:
            if self.free_starts(service, day):
                return day
            day += timedelta(days=1)
        return None

    # ------------------------------------------------------------------ changes

    def book(
        self,
        service: Service,
        day: date,
        start: time,
        *,
        name: str,
        phone: str,
        note: str = "",
        call_id: str | None = None,
    ) -> Booking:
        digits = _phone_or_refuse(phone)
        now = self.clock.now()
        self.business.check_day(day, now)
        self.business.check_start(service, day, start, now)
        stamp = now.isoformat(timespec="seconds")
        quarters = _quarters(start, service)
        with self._write() as conn:
            taken = self._taken(conn, day, None)
            bench = self._free_bench(taken, quarters)
            if bench is None:
                raise self._slot_taken(service, day, start, taken)
            reference = self._new_reference(conn)
            cursor = conn.execute(
                "INSERT INTO bookings (reference, service, day, start, minutes, bench, name, phone,"
                " note, status, call_id, created_at, updated_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'booked', ?, ?, ?)",
                (
                    reference,
                    service.id,
                    day.isoformat(),
                    f"{start:%H:%M}",
                    service.minutes,
                    bench,
                    name.strip(),
                    digits,
                    note.strip(),
                    call_id,
                    stamp,
                    stamp,
                ),
            )
            assert cursor.lastrowid is not None
            self._hold(conn, cursor.lastrowid, day, bench, quarters, service, start, taken)
            booking = self._booking_by_reference(conn, reference)
            assert booking is not None
            self._queue_text(conn, booking, "booked", stamp)
        return booking

    def move(self, reference: str, phone: str, day: date, start: time) -> Booking:
        now = self.clock.now()
        stamp = now.isoformat(timespec="seconds")
        with self._write() as conn:
            old = self._owned_booking(conn, reference, phone)
            self._check_change_notice(old, now)
            service = self._service_of(old)
            self.business.check_day(day, now)
            self.business.check_start(service, day, start, now)
            quarters = _quarters(start, service)
            taken = self._taken(conn, day, old.reference)
            bench = self._free_bench(taken, quarters)
            if bench is None:
                raise self._slot_taken(service, day, start, taken)
            booking_id = self._booking_id(conn, old.reference)
            conn.execute("DELETE FROM booking_units WHERE booking_id = ?", (booking_id,))
            self._hold(conn, booking_id, day, bench, quarters, service, start, taken)
            conn.execute(
                "UPDATE bookings SET day = ?, start = ?, bench = ?, updated_at = ? WHERE id = ?",
                (day.isoformat(), f"{start:%H:%M}", bench, stamp, booking_id),
            )
            booking = self._booking_by_reference(conn, old.reference)
            assert booking is not None
            self._queue_text(conn, booking, "moved", stamp)
        return booking

    def cancel(self, reference: str, phone: str) -> Booking:
        now = self.clock.now()
        stamp = now.isoformat(timespec="seconds")
        with self._write() as conn:
            old = self._owned_booking(conn, reference, phone)
            self._check_change_notice(old, now)
            booking_id = self._booking_id(conn, old.reference)
            conn.execute("DELETE FROM booking_units WHERE booking_id = ?", (booking_id,))
            conn.execute(
                "UPDATE bookings SET status = 'cancelled', updated_at = ? WHERE id = ?",
                (stamp, booking_id),
            )
            booking = self._booking_by_reference(conn, old.reference)
            assert booking is not None
            self._queue_text(conn, booking, "cancelled", stamp)
        return booking

    def take_message(
        self, name: str, phone: str, text: str, *, call_id: str | None = None
    ) -> Message:
        digits = _phone_or_refuse(phone)
        stamp = self.clock.now().isoformat(timespec="seconds")
        with self._write() as conn:
            cursor = conn.execute(
                "INSERT INTO messages (name, phone, text, call_id, created_at)"
                " VALUES (?, ?, ?, ?, ?)",
                (name.strip(), digits, text.strip(), call_id, stamp),
            )
            assert cursor.lastrowid is not None
            message_id = cursor.lastrowid
        return Message(message_id, name.strip(), digits, text.strip(), call_id, stamp)

    # ------------------------------------------------------------------ reading

    def get(self, reference: str) -> Booking | None:
        with self._connection() as conn:
            return self._booking_by_reference(conn, reference.strip().upper())

    def find(self, phone: str) -> list[Booking]:
        """Upcoming bookings made with a phone number, soonest first."""
        digits = _phone_or_refuse(phone)
        now = self.clock.now()
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM bookings WHERE phone = ? AND status = 'booked' ORDER BY day, start",
                (digits,),
            ).fetchall()
        bookings = [_booking(row) for row in rows]
        return [b for b in bookings if self.business.at(b.day, b.start) > now]

    def bookings(self, day: date | None = None, *, cancelled: bool = False) -> list[Booking]:
        sql = "SELECT * FROM bookings"
        where, args = [], []
        if day is not None:
            where.append("day = ?")
            args.append(day.isoformat())
        if not cancelled:
            where.append("status = 'booked'")
        if where:
            sql += " WHERE " + " AND ".join(where)
        with self._connection() as conn:
            rows = conn.execute(sql + " ORDER BY day, start, bench", args).fetchall()
        return [_booking(row) for row in rows]

    def messages(self) -> list[Message]:
        with self._connection() as conn:
            rows = conn.execute("SELECT * FROM messages ORDER BY id").fetchall()
        return [
            Message(r["id"], r["name"], r["phone"], r["text"], r["call_id"], r["created_at"])
            for r in rows
        ]

    def outbox(self) -> list[OutboxText]:
        with self._connection() as conn:
            rows = conn.execute("SELECT * FROM outbox ORDER BY id").fetchall()
        return [OutboxText(r["id"], r["phone"], r["kind"], r["reference"], r["text"]) for r in rows]

    # ------------------------------------------------------------------ internals

    def _taken(
        self, conn: sqlite3.Connection, day: date, ignore: str | None
    ) -> dict[int, set[int]]:
        """For one day: bench -> the quarters held on it, leaving out one booking if asked."""
        rows = conn.execute(
            "SELECT u.bench, u.quarter FROM booking_units u JOIN bookings b ON b.id = u.booking_id"
            " WHERE u.day = ? AND b.reference IS NOT ?",
            (day.isoformat(), ignore),
        ).fetchall()
        taken: dict[int, set[int]] = {b: set() for b in range(1, self.business.rules.benches + 1)}
        for row in rows:
            taken.setdefault(row["bench"], set()).add(row["quarter"])
        return taken

    def _free_bench(self, taken: dict[int, set[int]], quarters: range) -> int | None:
        """The first bench free for every quarter of the job."""
        for bench in range(1, self.business.rules.benches + 1):
            if not taken.get(bench, set()).intersection(quarters):
                return bench
        return None

    def _hold(
        self,
        conn: sqlite3.Connection,
        booking_id: int,
        day: date,
        bench: int,
        quarters: range,
        service: Service,
        start: time,
        taken: dict[int, set[int]],
    ) -> None:
        try:
            conn.executemany(
                "INSERT INTO booking_units (day, bench, quarter, booking_id) VALUES (?, ?, ?, ?)",
                [(day.isoformat(), bench, q, booking_id) for q in quarters],
            )
        except sqlite3.IntegrityError:
            # Only reachable if the free check above were wrong: the database refuses the overlap.
            raise self._slot_taken(service, day, start, taken) from None

    def _slot_taken(
        self, service: Service, day: date, start: time, taken: dict[int, set[int]]
    ) -> SlotTaken:
        candidates = self.business.candidate_starts(service, day, self.clock.now())
        free = [
            t
            for t in candidates
            if t != start and self._free_bench(taken, _quarters(t, service)) is not None
        ]
        wanted = start.hour * 60 + start.minute
        nearest = sorted(sorted(free, key=lambda t: abs(t.hour * 60 + t.minute - wanted))[:2])
        if nearest:
            times = " and ".join(f"{t:%H:%M}" for t in nearest)
            return SlotTaken(
                f"That time is already booked. The nearest free times that day are {times}.",
                nearest,
            )
        return SlotTaken("That time is already booked, and nothing else is free that day.", [])

    def _new_reference(self, conn: sqlite3.Connection) -> str:
        for _ in range(50):
            reference = self.references()
            seen = conn.execute("SELECT 1 FROM bookings WHERE reference = ?", (reference,))
            if seen.fetchone() is None:
                return reference
        raise RuntimeError("couldn't find an unused booking reference in 50 tries")

    def _owned_booking(self, conn: sqlite3.Connection, reference: str, phone: str) -> Booking:
        digits = normalize_phone(phone)
        booking = self._booking_by_reference(conn, reference.strip().upper())
        if booking is None or digits is None or booking.phone != digits:
            raise NotFound("There's no booking with that reference and phone number.")
        if booking.status == "cancelled":
            raise Refused("That booking has already been cancelled.")
        return booking

    def _check_change_notice(self, booking: Booking, now: datetime) -> None:
        starts = self.business.at(booking.day, booking.start)
        if starts <= now:
            raise Refused("That appointment time has already passed.")
        minutes = self.business.rules.change_notice_minutes
        if starts - now < timedelta(minutes=minutes):
            hours = f"{minutes // 60} hours" if minutes % 60 == 0 else f"{minutes} minutes"
            raise TooLate(
                f"That appointment is less than {hours} away, so it can't be changed now."
            )

    def _service_of(self, booking: Booking) -> Service:
        service = self.business.service(booking.service)
        if service is None:
            raise Refused("That booking is for a service the workshop no longer offers.")
        return service

    def _booking_id(self, conn: sqlite3.Connection, reference: str) -> int:
        row = conn.execute("SELECT id FROM bookings WHERE reference = ?", (reference,)).fetchone()
        return int(row["id"])

    def _booking_by_reference(self, conn: sqlite3.Connection, reference: str) -> Booking | None:
        row = conn.execute("SELECT * FROM bookings WHERE reference = ?", (reference,)).fetchone()
        return _booking(row) if row else None

    def _queue_text(
        self, conn: sqlite3.Connection, booking: Booking, kind: str, stamp: str
    ) -> None:
        service = self.business.service(booking.service)
        what = service.name.lower() if service else booking.service
        when = f"{format_day(booking.day)} at {booking.start:%H:%M}"
        name = self.business.name
        call = self.business.phone
        if kind == "booked":
            text = f"{name}: your {what} is booked for {when}. Ref {booking.reference}."
        elif kind == "moved":
            text = f"{name}: your {what} has moved to {when}. Ref {booking.reference}."
        else:
            text = f"{name}: your {what} on {when} is cancelled. Ref {booking.reference}."
        if kind != "cancelled":
            text += f" To change it, call {call}."
        conn.execute(
            "INSERT INTO outbox (phone, kind, reference, text, created_at) VALUES (?, ?, ?, ?, ?)",
            (booking.phone, kind, booking.reference, text, stamp),
        )


def _quarters(start: time, service: Service) -> range:
    first = (start.hour * 60 + start.minute) // UNIT_MINUTES
    return range(first, first + service.minutes // UNIT_MINUTES)


def _phone_or_refuse(phone: str) -> str:
    digits = normalize_phone(phone)
    if digits is None:
        raise Refused("That doesn't look like a UK phone number.")
    return digits


def _booking(row: sqlite3.Row) -> Booking:
    return Booking(
        reference=row["reference"],
        service=row["service"],
        day=date.fromisoformat(row["day"]),
        start=time.fromisoformat(row["start"]),
        minutes=row["minutes"],
        bench=row["bench"],
        name=row["name"],
        phone=row["phone"],
        note=row["note"],
        status=row["status"],
        call_id=row["call_id"],
    )
