from __future__ import annotations

import contextlib
import multiprocessing
import sqlite3
import threading
from collections.abc import Callable
from datetime import date, time
from multiprocessing.synchronize import Barrier
from pathlib import Path
from typing import Any

import pytest

from callbook.business import Business, Refused, Service, load_business
from callbook.clock import FixedClock
from callbook.store import (
    BookingStore,
    NotFound,
    SlotTaken,
    TooLate,
    format_phone,
    normalize_phone,
)
from tests.conftest import NOW

THURSDAY = date(2026, 12, 10)
PHONE = "07700 900123"


@pytest.fixture
def store(db_path: Path, business: Business, clock: FixedClock) -> BookingStore:
    return BookingStore(db_path, business, clock)


def service(business: Business, key: str) -> Service:
    found = business.service(key)
    assert found is not None
    return found


def book(store: BookingStore, key: str, day: date, start: time, **kw: Any) -> Any:
    kw.setdefault("name", "Ada Sprocket")
    kw.setdefault("phone", PHONE)
    return store.book(service(store.business, key), day, start, **kw)


def assert_units_match_bookings(path: Path) -> None:
    """Every active booking holds exactly its quarter hours, and nothing else is held."""
    conn = sqlite3.connect(path)
    try:
        held = conn.execute(
            "SELECT b.reference, COUNT(*), b.minutes / 15 FROM booking_units u"
            " JOIN bookings b ON b.id = u.booking_id GROUP BY b.id"
        ).fetchall()
        for reference, count, expected in held:
            assert count == expected, reference
        active = conn.execute("SELECT COUNT(*) FROM bookings WHERE status = 'booked'").fetchone()
        assert active[0] == len(held)
    finally:
        conn.close()


# ---------------------------------------------------------------------------- booking


def test_a_booking_gets_a_reference_a_bench_and_a_confirmation_text(store: BookingStore) -> None:
    booking = book(store, "basic-service", THURSDAY, time(10, 0), note="squeaky brakes")
    assert booking.reference.startswith("QB-") and len(booking.reference) == 8
    assert booking.bench == 1 and booking.ends == time(11, 0)
    assert booking.phone == "07700900123" and booking.status == "booked"
    assert store.get(booking.reference) == booking
    [text] = store.outbox()
    assert text.kind == "booked" and text.phone == "07700900123"
    assert text.text == (
        f"Quillbrook Cycles: your basic service is booked for Thursday 10 December at 10:00. "
        f"Ref {booking.reference}. To change it, call 01632 960140."
    )


def test_two_benches_take_two_jobs_and_the_third_is_refused(store: BookingStore) -> None:
    first = book(store, "basic-service", THURSDAY, time(10, 0))
    second = book(store, "gear-tune", THURSDAY, time(10, 0), name="Callum Freewheel")
    assert {first.bench, second.bench} == {1, 2}
    with pytest.raises(SlotTaken) as caught:
        book(store, "basic-service", THURSDAY, time(10, 0), name="Bea Spoke")
    # Bench 2 frees at 10:45, so 11:00 is the nearest start after; 09:00 the nearest before.
    assert caught.value.alternatives == [time(9, 0), time(11, 0)]
    assert caught.value.reason == (
        "That time is already booked. The nearest free times that day are 09:00 and 11:00."
    )
    assert len(store.bookings()) == 2


def test_a_job_overlapping_part_of_another_is_refused(store: BookingStore) -> None:
    book(store, "full-service", THURSDAY, time(10, 0))  # 10:00 to 12:30
    book(store, "full-service", THURSDAY, time(10, 0), name="Callum Freewheel")
    with pytest.raises(SlotTaken):
        book(store, "basic-service", THURSDAY, time(12, 0), name="Bea Spoke")
    assert book(store, "basic-service", THURSDAY, time(12, 30), name="Bea Spoke").bench == 1


def test_free_starts_leave_out_times_with_no_bench_free(store: BookingStore) -> None:
    basic = service(store.business, "basic-service")
    book(store, "full-service", THURSDAY, time(10, 0))
    book(store, "full-service", THURSDAY, time(10, 0), name="Callum Freewheel")
    starts = store.free_starts(basic, THURSDAY)
    assert time(9, 0) in starts  # finishes at 10:00, just as both full services start
    assert time(9, 30) not in starts and time(12, 0) not in starts
    assert starts[1] == time(12, 30)
    assert store.free_starts(basic, THURSDAY, after=time(15, 0))[0] == time(15, 0)


def test_a_free_day_offers_every_allowed_start(store: BookingStore) -> None:
    basic = service(store.business, "basic-service")
    assert store.free_starts(basic, THURSDAY) == store.business.candidate_starts(
        basic, THURSDAY, NOW
    )


def test_next_free_day_skips_full_and_closed_days(store: BookingStore) -> None:
    full = service(store.business, "full-service")
    christmas_eve = date(2026, 12, 24)
    for start in (time(9, 0), time(11, 30), time(14, 0)):
        for name in ("Ada Sprocket", "Callum Freewheel"):
            book(store, "full-service", christmas_eve, start, name=name)
    assert store.free_starts(full, christmas_eve) == []
    # 25 and 26 December are closed; Sunday 27 December is open.
    assert store.next_free_day(full, date(2026, 12, 23)) == date(2026, 12, 27)


def test_the_rules_are_enforced_by_the_store_too(store: BookingStore) -> None:
    with pytest.raises(Refused, match="Christmas Day"):
        book(store, "basic-service", date(2026, 12, 25), time(10, 0))
    with pytest.raises(Refused, match="on the hour or half hour"):
        book(store, "basic-service", THURSDAY, time(10, 10))
    with pytest.raises(Refused, match="UK phone number"):
        book(store, "basic-service", THURSDAY, time(10, 0), phone="555-0100")
    assert store.bookings() == [] and store.outbox() == []


def test_references_never_repeat(db_path: Path, business: Business, clock: FixedClock) -> None:
    codes = iter(["QB-00001", "QB-00001", "QB-00001", "QB-00002"])
    store = BookingStore(db_path, business, clock, references=lambda: next(codes))
    assert book(store, "basic-service", THURSDAY, time(10, 0)).reference == "QB-00001"
    assert book(store, "basic-service", THURSDAY, time(12, 0)).reference == "QB-00002"


# ---------------------------------------------------------------------------- moving, cancelling


def test_moving_frees_the_old_time_and_texts_the_new_one(store: BookingStore) -> None:
    booking = book(store, "basic-service", THURSDAY, time(10, 0))
    moved = store.move(booking.reference, "+44 7700 900123", date(2026, 12, 11), time(14, 30))
    assert (moved.reference, moved.day, moved.start) == (
        booking.reference,
        date(2026, 12, 11),
        time(14, 30),
    )
    assert store.bookings(THURSDAY) == []
    assert store.outbox()[-1].kind == "moved"
    assert "has moved to Friday 11 December at 14:30" in store.outbox()[-1].text
    assert_units_match_bookings(store.path)


def test_a_booking_can_move_onto_part_of_its_own_time(store: BookingStore) -> None:
    mine = book(store, "full-service", THURSDAY, time(10, 0))
    book(store, "full-service", THURSDAY, time(10, 0), name="Callum Freewheel")
    moved = store.move(mine.reference, PHONE, THURSDAY, time(11, 0))
    assert moved.start == time(11, 0) and moved.bench == mine.bench
    assert_units_match_bookings(store.path)


def test_moving_onto_a_full_time_is_refused_and_changes_nothing(store: BookingStore) -> None:
    mine = book(store, "basic-service", THURSDAY, time(10, 0))
    book(store, "basic-service", THURSDAY, time(14, 0), name="Callum Freewheel")
    book(store, "basic-service", THURSDAY, time(14, 0), name="Bea Spoke")
    with pytest.raises(SlotTaken):
        store.move(mine.reference, PHONE, THURSDAY, time(14, 0))
    assert store.get(mine.reference) == mine
    assert_units_match_bookings(store.path)


def test_cancelling_frees_the_slot_and_keeps_the_record(store: BookingStore) -> None:
    first = book(store, "basic-service", THURSDAY, time(10, 0))
    book(store, "basic-service", THURSDAY, time(10, 0), name="Callum Freewheel")
    cancelled = store.cancel(first.reference, PHONE)
    assert cancelled.status == "cancelled"
    assert book(store, "basic-service", THURSDAY, time(10, 0), name="Bea Spoke").bench == 1
    assert [b.status for b in store.bookings(cancelled=True)].count("cancelled") == 1
    cancellation = store.outbox()[2]
    assert cancellation.kind == "cancelled" and cancellation.reference == first.reference
    assert cancellation.text == (
        f"Quillbrook Cycles: your basic service on Thursday 10 December at 10:00 is cancelled. "
        f"Ref {first.reference}."
    )


def test_the_wrong_phone_or_reference_finds_nothing(store: BookingStore) -> None:
    booking = book(store, "basic-service", THURSDAY, time(10, 0))
    reason = "There's no booking with that reference and phone number."
    with pytest.raises(NotFound, match=reason):
        store.cancel(booking.reference, "07700 900999")
    with pytest.raises(NotFound, match=reason):
        store.move("QB-99999", PHONE, THURSDAY, time(12, 0))
    with pytest.raises(NotFound, match=reason):
        store.cancel(booking.reference, "not a number")
    assert store.get(booking.reference) == booking


def test_a_cancelled_booking_cant_be_cancelled_or_moved_again(store: BookingStore) -> None:
    booking = book(store, "basic-service", THURSDAY, time(10, 0))
    store.cancel(booking.reference, PHONE)
    with pytest.raises(Refused, match="already been cancelled"):
        store.cancel(booking.reference, PHONE)
    with pytest.raises(Refused, match="already been cancelled"):
        store.move(booking.reference, PHONE, THURSDAY, time(12, 0))


def test_changes_inside_two_hours_are_refused(store: BookingStore, clock: FixedClock) -> None:
    soon = book(store, "basic-service", date(2026, 12, 8), time(12, 0))  # now is 10:10
    with pytest.raises(TooLate) as caught:
        store.cancel(soon.reference, PHONE)
    assert caught.value.reason == (
        "That appointment is less than 2 hours away, so it can't be changed now."
    )
    with pytest.raises(TooLate):
        store.move(soon.reference, PHONE, THURSDAY, time(10, 0))
    clock.advance(hours=3)
    with pytest.raises(Refused, match="already passed"):
        store.cancel(soon.reference, PHONE)


def test_changes_with_more_than_two_hours_notice_go_through(store: BookingStore) -> None:
    later = book(store, "basic-service", date(2026, 12, 8), time(12, 30))  # 2 h 20 min away
    assert store.cancel(later.reference, PHONE).status == "cancelled"


def test_find_lists_upcoming_bookings_for_a_number(store: BookingStore, clock: FixedClock) -> None:
    today = book(store, "puncture-repair", date(2026, 12, 8), time(11, 30))
    thursday = book(store, "basic-service", THURSDAY, time(10, 0))
    book(store, "basic-service", THURSDAY, time(12, 0), phone="01632 960999")
    assert [b.reference for b in store.find("+447700900123")] == [
        today.reference,
        thursday.reference,
    ]
    clock.advance(hours=2)
    assert [b.reference for b in store.find(PHONE)] == [thursday.reference]


def test_messages_are_kept_with_a_normalised_number(store: BookingStore) -> None:
    message = store.take_message("Bea Spoke", "01632 960 555", "Is my wheel ready?", call_id="c1")
    assert message.phone == "01632960555"
    assert store.messages() == [message]
    with pytest.raises(Refused):
        store.take_message("Bea Spoke", "12", "hello")
    assert len(store.messages()) == 1


# ---------------------------------------------------------------------------- phone numbers


@pytest.mark.parametrize(
    ("text", "digits"),
    [
        ("07700 900123", "07700900123"),
        ("07700-900-123", "07700900123"),
        ("+44 7700 900123", "07700900123"),
        ("+44 (0)7700 900123", "07700900123"),
        ("0044 1632 960140", "01632960140"),
        ("(01632) 960140", "01632960140"),
        ("016977 4321", "0169774321"),
        ("0800 123456", "0800123456"),
    ],
)
def test_uk_numbers_are_normalised(text: str, digits: str) -> None:
    assert normalize_phone(text) == digits


@pytest.mark.parametrize(
    "text", ["", "12345", "07700 9001", "0770090012", "+1 555 010 0199", "077OO 900123"]
)
def test_things_that_arent_uk_numbers_are_rejected(text: str) -> None:
    assert normalize_phone(text) is None


def test_numbers_are_grouped_for_reading() -> None:
    assert format_phone("07700900123") == "07700 900123"


# ---------------------------------------------------------------------------- never twice


def test_the_database_itself_refuses_an_overlap(store: BookingStore) -> None:
    booking = book(store, "basic-service", THURSDAY, time(10, 0))
    conn = sqlite3.connect(store.path)
    try:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO booking_units (day, bench, quarter, booking_id) VALUES (?, ?, ?, 1)",
                ("2026-12-10", booking.bench, 40 + 1),  # 10:15, inside the booking
            )
    finally:
        conn.close()


def test_a_broken_free_check_still_cant_double_book(
    store: BookingStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    def always_bench_one(taken: dict[int, set[int]], quarters: range) -> int:
        return 1

    monkeypatch.setattr(store, "_free_bench", always_bench_one)
    book(store, "basic-service", THURSDAY, time(10, 0))
    with pytest.raises(SlotTaken):
        book(store, "gear-tune", THURSDAY, time(10, 30), name="Callum Freewheel")
    assert len(store.bookings()) == 1 and store.outbox()[0].kind == "booked"
    assert len(store.outbox()) == 1
    assert_units_match_bookings(store.path)


def race(attempts: int, start: Callable[[int], None]) -> None:
    threads = [threading.Thread(target=start, args=(i,)) for i in range(attempts)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
        assert not t.is_alive()


def test_eight_threads_racing_for_one_slot_get_two_bookings(
    db_path: Path, business: Business
) -> None:
    BookingStore(db_path, business, FixedClock(NOW))  # create the schema once
    barrier = threading.Barrier(8)
    results: list[str] = []

    def attempt(i: int) -> None:
        store = BookingStore(db_path, business, FixedClock(NOW))
        barrier.wait()
        try:
            book(store, "basic-service", THURSDAY, time(10, 0), name=f"Caller {i}")
            results.append("booked")
        except SlotTaken:
            results.append("taken")

    race(8, attempt)
    assert sorted(results) == ["booked"] * 2 + ["taken"] * 6
    store = BookingStore(db_path, business, FixedClock(NOW))
    assert sorted(b.bench for b in store.bookings()) == [1, 2]
    assert_units_match_bookings(db_path)


def test_overlapping_jobs_racing_never_share_a_bench(db_path: Path, business: Business) -> None:
    BookingStore(db_path, business, FixedClock(NOW))
    jobs = [
        ("full-service", time(10, 0)),
        ("basic-service", time(11, 0)),
        ("gear-tune", time(12, 0)),
        ("wheel-true", time(10, 30)),
    ] * 3
    barrier = threading.Barrier(len(jobs))

    def attempt(i: int) -> None:
        store = BookingStore(db_path, business, FixedClock(NOW))
        key, start = jobs[i]
        barrier.wait()
        with contextlib.suppress(SlotTaken):
            book(store, key, THURSDAY, start, name=f"Caller {i}")

    race(len(jobs), attempt)
    assert_units_match_bookings(db_path)
    store = BookingStore(db_path, business, FixedClock(NOW))
    by_bench: dict[int, list[tuple[time, time]]] = {}
    for b in store.bookings(THURSDAY):
        by_bench.setdefault(b.bench, []).append((b.start, b.ends))
    for spans in by_bench.values():
        spans.sort()
        for (_, end), (next_start, _) in zip(spans, spans[1:], strict=False):
            assert end <= next_start


def _book_in_another_process(path: str, barrier: Barrier, results: Any, i: int) -> None:
    store = BookingStore(path, load_business(), FixedClock(NOW))
    barrier.wait()
    try:
        book(store, "basic-service", THURSDAY, time(10, 0), name=f"Caller {i}")
        results.put("booked")
    except SlotTaken:
        results.put("taken")


def test_four_processes_racing_for_one_slot_get_two_bookings(
    db_path: Path, business: Business
) -> None:
    BookingStore(db_path, business, FixedClock(NOW))
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(4)
    results = ctx.Queue()
    procs = [
        ctx.Process(target=_book_in_another_process, args=(str(db_path), barrier, results, i))
        for i in range(4)
    ]
    for p in procs:
        p.start()
    outcomes = sorted(results.get(timeout=60) for _ in procs)
    for p in procs:
        p.join(timeout=60)
        assert p.exitcode == 0
    assert outcomes == ["booked", "booked", "taken", "taken"]
    assert_units_match_bookings(db_path)
