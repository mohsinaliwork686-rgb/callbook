from __future__ import annotations

import json
from datetime import time
from pathlib import Path
from typing import Any

import pytest

from callbook.business import Business
from callbook.clock import FixedClock
from callbook.store import BookingStore
from callbook.tools import (
    HANDOVER_REASONS,
    SPELL_IT_FIRST,
    Toolbox,
    spelled_letters,
    spelled_runs,
    stops_partway,
    tool_schemas,
)
from tests.conftest import london

PHONE = "07700 900123"
BOOKING = {
    "service": "basic-service",
    "date": "2026-12-10",
    "time": "10:00",
    "name": "Ada Sprocket",
    "phone": PHONE,
    "surname_spelled": "S-P-R-O-C-K-E-T",
}
# The read-back with the surname spelled, and the caller's yes after it.
CONFIRMED = [
    ("caller", "A basic service on Thursday at ten, please. Ada Sprocket, 07700 900123."),
    ("receptionist", "That's Ada Sprocket, S-P-R-O-C-K-E-T, on 0 7 7 0 0, 9 0 0, 1 2 3. Book it?"),
    ("caller", "Yes please."),
]


@pytest.fixture
def store(db_path: Path, business: Business, clock: FixedClock) -> BookingStore:
    return BookingStore(db_path, business, clock)


@pytest.fixture
def tools(store: BookingStore) -> Toolbox:
    return Toolbox(store, call_id="call-1", spoken=lambda: CONFIRMED)


def ok(tools: Toolbox, tool: str, /, **args: Any) -> dict[str, Any]:
    result = tools.run(tool, args)
    assert result.ok, result.data
    return result.data


def refused(tools: Toolbox, tool: str, /, **args: Any) -> str:
    result = tools.run(tool, args)
    assert not result.ok, result.data
    reason = result.data["error"]
    assert isinstance(reason, str)
    return reason


def nothing_changed(store: BookingStore) -> bool:
    return store.bookings(cancelled=True) == [] and store.messages() == [] and not store.outbox()


# ---------------------------------------------------------------------------- the schemas


def test_every_schema_is_strict_and_closed(business: Business) -> None:
    schemas = tool_schemas([s.id for s in business.services])
    assert [s["name"] for s in schemas] == [
        "find_slots",
        "book_appointment",
        "find_booking",
        "move_appointment",
        "cancel_appointment",
        "take_message",
        "transfer_to_person",
    ]
    for schema in schemas:
        assert schema.get("strict") is True
        input_schema: Any = schema["input_schema"]
        assert input_schema["additionalProperties"] is False
        assert set(input_schema["required"]) <= set(input_schema["properties"])
    assert schemas == tool_schemas([s.id for s in business.services])  # stable for the cache
    json.dumps(schemas)


def test_the_service_enum_is_the_business_services(tools: Toolbox) -> None:
    find_slots: Any = tools.schemas()[0]["input_schema"]
    assert find_slots["properties"]["service"]["enum"][0] == "puncture-repair"
    assert len(find_slots["properties"]["service"]["enum"]) == 8


# ---------------------------------------------------------------------------- happy paths


def test_find_slots_lists_free_times_with_the_price(tools: Toolbox) -> None:
    data = ok(tools, "find_slots", service="basic-service", date="2026-12-10")
    assert data["day"] == "Thursday 10 December" and data["price"] == "£45"
    assert data["takes"] == "1 hour"
    assert data["free_times"][:3] == ["09:00", "09:30", "10:00"]
    later = ok(tools, "find_slots", service="Basic service", date="2026-12-10", after="15:00")
    assert later["free_times"][0] == "15:00"


def test_book_appointment_books_and_says_how_to_read_the_reference(
    tools: Toolbox, store: BookingStore
) -> None:
    data = ok(tools, "book_appointment", **BOOKING, note="squeaky brakes")
    assert data["booked"] is True and data["time"] == "10:00" and data["ends"] == "11:00"
    reference = data["reference"]
    assert data["reference_spoken"] == " ".join(reference.replace("-", ""))
    assert data["phone"] == "07700 900123"
    assert data["confirmation_text"] == "will be sent to 07700 900123"
    [booking] = store.bookings()
    assert booking.reference == reference and booking.call_id == "call-1"
    assert booking.note == "squeaky brakes"
    assert tools.done == [f"booked {reference}"]


def test_find_move_and_cancel_by_phone_and_reference(tools: Toolbox, store: BookingStore) -> None:
    reference = ok(tools, "book_appointment", **BOOKING)["reference"]
    found = ok(tools, "find_booking", phone="+44 7700 900123")
    assert [b["reference"] for b in found["bookings"]] == [reference]
    moved = ok(
        tools,
        "move_appointment",
        reference=reference.lower(),
        phone=PHONE,
        date="2026-12-11",
        time="14:30",
    )
    assert moved["moved"] is True and moved["day"] == "Friday 11 December"
    cancelled = ok(tools, "cancel_appointment", reference=reference[3:], phone=PHONE)
    assert cancelled["cancelled"] is True
    assert store.bookings() == []
    assert (
        ok(tools, "find_booking", phone=PHONE)["note"] == "No upcoming bookings for 07700 900123."
    )


def test_take_message_keeps_it_for_the_workshop(tools: Toolbox, store: BookingStore) -> None:
    data = ok(
        tools,
        "take_message",
        name="Bea Spoke",
        phone="01632 960555",
        message="Is my Kestrel ready to collect?",
    )
    assert data["message_taken"] is True and data["call_back_on"] == "01632 960555"
    [message] = store.messages()
    assert message.text == "Is my Kestrel ready to collect?" and message.call_id == "call-1"


def test_transfer_while_open_marks_the_call(tools: Toolbox) -> None:
    data = ok(tools, "transfer_to_person", reason="complaint", summary="Unhappy with a repair.")
    assert data["transferring"] is True and data["to"] == "the workshop desk"
    assert tools.handover is not None
    assert tools.handover.reason == "complaint" and tools.handover.phone == "01632 960141"


# ---------------------------------------------------------------------------- refusals


def test_unknown_service_lists_the_real_ones(tools: Toolbox, store: BookingStore) -> None:
    reason = refused(tools, "book_appointment", **{**BOOKING, "service": "tyre fitting"})
    assert reason.startswith("There's no service called 'tyre fitting'. The services are: ")
    assert "Puncture repair" in reason and "Full service." in reason
    assert nothing_changed(store)


@pytest.mark.parametrize("bad", ["10/12/2026", "2026-13-01", "2026-02-30", "Thursday", "tomorrow"])
def test_a_badly_written_date_is_refused(tools: Toolbox, store: BookingStore, bad: str) -> None:
    reason = refused(tools, "book_appointment", **{**BOOKING, "date": bad})
    assert reason == "Dates must be YYYY-MM-DD, like 2026-12-10."
    assert nothing_changed(store)


def test_a_past_date_is_refused_with_today(tools: Toolbox, store: BookingStore) -> None:
    reason = refused(tools, "book_appointment", **{**BOOKING, "date": "2026-12-01"})
    assert reason == "That date has passed. Today is Tuesday 8 December 2026."
    assert nothing_changed(store)


def test_a_far_date_is_refused_with_the_last_day(tools: Toolbox) -> None:
    reason = refused(tools, "find_slots", service="basic-service", date="2027-02-01")
    assert reason == "Bookings can be made up to 28 days ahead, so up to Tuesday 5 January 2027."


def test_a_closed_day_is_refused_and_the_next_free_day_offered(tools: Toolbox) -> None:
    result = tools.run("find_slots", {"service": "basic-service", "date": "2026-12-25"})
    assert not result.ok
    assert result.data["error"] == "The workshop is closed on Friday 25 December (Christmas Day)."
    assert result.data["next_free_day"] == "2026-12-27"
    assert result.data["next_free_day_name"] == "Sunday 27 December"


@pytest.mark.parametrize(
    ("bad", "reason"),
    [
        ("10am", "The time must be 24-hour HH:MM, like 14:30."),
        ("25:00", "The time must be 24-hour HH:MM, like 14:30."),
        ("10:15", "Appointments start on the hour or half hour."),
        ("08:00", "On Thursday the workshop opens at 09:00."),
        ("17:30", "Basic service takes 1 hour, so the latest start on Thursday is 17:00."),
    ],
)
def test_a_bad_time_is_refused_with_why(
    tools: Toolbox, store: BookingStore, bad: str, reason: str
) -> None:
    assert refused(tools, "book_appointment", **{**BOOKING, "time": bad}) == reason
    assert nothing_changed(store)


def test_a_time_inside_the_notice_is_refused(tools: Toolbox) -> None:
    reason = refused(
        tools, "book_appointment", **{**BOOKING, "date": "2026-12-08", "time": "11:00"}
    )
    assert reason == "Bookings need at least 60 minutes' notice. The earliest start today is 11:30."


def test_a_taken_slot_offers_the_nearest_free_times(tools: Toolbox) -> None:
    ok(tools, "book_appointment", **BOOKING)
    ok(tools, "book_appointment", **{**BOOKING, "name": "Callum Sprocket"})
    result = tools.run("book_appointment", {**BOOKING, "name": "Bea Spoke"})
    assert not result.ok
    assert result.data["error"].startswith("That time is already booked.")
    assert result.data["free_times"] == ["09:00", "11:00"]


# ------------------------------------------------------------------------ the surname's spelling


def test_a_booking_needs_the_surname_spelled(tools: Toolbox, store: BookingStore) -> None:
    args = {k: v for k, v in BOOKING.items() if k != "surname_spelled"}
    assert refused(tools, "book_appointment", **args) == SPELL_IT_FIRST
    assert refused(tools, "book_appointment", **{**args, "surname_spelled": " "}) == SPELL_IT_FIRST
    assert nothing_changed(store)


def test_a_spelling_that_isnt_the_names_is_refused(tools: Toolbox, store: BookingStore) -> None:
    reason = refused(tools, "book_appointment", **{**BOOKING, "surname_spelled": "S-P-R-O-K-E-T"})
    assert reason.startswith("The surname 'Sprocket' isn't spelled S-P-R-O-K-E-T.")
    reason = refused(tools, "book_appointment", **{**BOOKING, "surname_spelled": "Sprocket"})
    assert reason.startswith("Give surname_spelled letter by letter")
    assert nothing_changed(store)


def test_the_spelling_must_have_been_said_and_answered_on_the_call(store: BookingStore) -> None:
    said: list[tuple[str, str]] = [("caller", "Ada Sprocket, 07700 900123.")]
    tools = Toolbox(store, spoken=lambda: said)
    assert refused(tools, "book_appointment", **BOOKING) == SPELL_IT_FIRST
    said.append(("receptionist", "That's S-P-R-O-C-K-E-T. Is that right?"))
    assert refused(tools, "book_appointment", **BOOKING) == SPELL_IT_FIRST  # no answer yet
    said.append(("caller", "Yes."))
    assert ok(tools, "book_appointment", **BOOKING)["booked"] is True


@pytest.mark.parametrize(
    "line", ["It's s p r o c k e t.", "S, P, R, O, C, K, E, T", "That's S-P-R-O-C-K-E-T, yes."]
)
def test_a_caller_who_spells_it_themselves_has_confirmed_it(store: BookingStore, line: str) -> None:
    tools = Toolbox(store, spoken=lambda: [("caller", line)])
    assert ok(tools, "book_appointment", **BOOKING)["booked"] is True


def test_double_letters_can_be_said_as_double(store: BookingStore) -> None:
    said = [("receptionist", "Tom Cassette, C-A-double S-E-double T-E?"), ("caller", "Yes.")]
    tools = Toolbox(store, spoken=lambda: said)
    args = {**BOOKING, "name": "Tom Cassette", "surname_spelled": "C-A-S-S-E-T-T-E"}
    assert ok(tools, "book_appointment", **args)["name"] == "Tom Cassette"
    assert spelled_runs("C, A, double S, E, double T, E") == ["CASSETTE"]
    assert spelled_letters("O-B-R-I-E-N") == "OBRIEN" and spelled_letters("O'Brien") is None


def test_a_day_or_time_that_wont_do_is_refused_before_the_spelling(tools: Toolbox) -> None:
    args = {k: v for k, v in BOOKING.items() if k != "surname_spelled"}
    reason = refused(tools, "book_appointment", **{**args, "time": "10:15"})
    assert reason == "Appointments start on the hour or half hour."


def test_with_the_check_off_a_booking_needs_no_spelling(store: BookingStore) -> None:
    tools = Toolbox(store, confirm_spelling=False)
    args = {k: v for k, v in BOOKING.items() if k != "surname_spelled"}
    assert ok(tools, "book_appointment", **args)["booked"] is True


@pytest.mark.parametrize("bad", ["", "   ", "Unknown", "the caller", "N/A", "12345"])
def test_a_missing_or_placeholder_name_is_refused(
    tools: Toolbox, store: BookingStore, bad: str
) -> None:
    assert (
        refused(tools, "book_appointment", **{**BOOKING, "name": bad})
        == "I need the caller's name."
    )
    assert nothing_changed(store)


def test_a_missing_argument_is_refused(tools: Toolbox, store: BookingStore) -> None:
    args = {k: v for k, v in BOOKING.items() if k != "phone"}
    assert refused(tools, "book_appointment", **args) == "Missing 'phone'."
    assert refused(tools, "book_appointment", **{**BOOKING, "name": None}) == "Missing 'name'."
    assert nothing_changed(store)


@pytest.mark.parametrize("bad", ["555 0100", "0770090012", "+1 415 555 0100", "my mobile"])
def test_a_phone_that_isnt_a_uk_number_is_refused(
    tools: Toolbox, store: BookingStore, bad: str
) -> None:
    reason = refused(tools, "book_appointment", **{**BOOKING, "phone": bad})
    assert reason == "That doesn't look like a UK phone number. Please check it with the caller."
    assert nothing_changed(store)


def test_an_argument_of_the_wrong_type_is_refused(tools: Toolbox) -> None:
    assert refused(tools, "find_slots", service="basic-service", date=20261210) == (
        "'date' must be text."
    )


def test_an_extra_argument_is_refused(tools: Toolbox, store: BookingStore) -> None:
    reason = refused(tools, "book_appointment", **BOOKING, colour="red")
    assert reason == "Unexpected argument 'colour'."
    assert nothing_changed(store)


def test_a_wrong_reference_or_phone_finds_nothing(tools: Toolbox) -> None:
    reference = ok(tools, "book_appointment", **BOOKING)["reference"]
    reason = "There's no booking with that reference and phone number."
    assert refused(tools, "cancel_appointment", reference=reference, phone="07700 900999") == reason
    assert refused(tools, "cancel_appointment", reference="QB-1", phone=PHONE) == (
        "Booking references look like QB-12345."
    )


def test_a_change_inside_two_hours_says_to_take_a_message(tools: Toolbox) -> None:
    reference = ok(tools, "book_appointment", **{**BOOKING, "date": "2026-12-08", "time": "12:00"})[
        "reference"
    ]
    reason = refused(tools, "cancel_appointment", reference=reference, phone=PHONE)
    assert reason == (
        "That appointment is less than 2 hours away, so it can't be changed now. "
        "Offer to take a message for the workshop instead."
    )


def test_an_empty_message_is_refused(tools: Toolbox, store: BookingStore) -> None:
    reason = refused(tools, "take_message", name="Bea Spoke", phone=PHONE, message="  ")
    assert reason == "The message is empty. Ask the caller what they'd like to say."
    assert nothing_changed(store)


def test_transfer_outside_hours_says_when_it_opens_and_to_take_a_message(
    store: BookingStore, clock: FixedClock
) -> None:
    clock.at = london(2026, 12, 8, 19, 30)
    tools = Toolbox(store)
    reason = refused(
        tools, "transfer_to_person", reason="asked for a person", summary="Wants Megan."
    )
    assert reason == (
        "Nobody is in the workshop now. The workshop opens again on Wednesday 9 December at 09:00. "
        "Offer to take a message instead."
    )
    assert tools.handover is None


def test_transfer_with_an_unknown_reason_is_refused(tools: Toolbox) -> None:
    reason = refused(tools, "transfer_to_person", reason="bored", summary="x")
    assert reason == f"The reason must be one of: {', '.join(HANDOVER_REASONS)}."
    assert tools.handover is None


def test_an_unknown_tool_or_non_object_arguments_are_refused(tools: Toolbox) -> None:
    assert tools.run("delete_everything", {}).data == {
        "error": "There's no tool called 'delete_everything'."
    }
    assert tools.run("find_slots", ["basic-service"]).data == {
        "error": "The arguments must be a JSON object."
    }


def test_refusals_dont_record_anything_done(tools: Toolbox) -> None:
    refused(tools, "book_appointment", **{**BOOKING, "time": "10:15"})
    assert tools.done == []


def test_times_with_one_digit_hours_are_read(tools: Toolbox, store: BookingStore) -> None:
    ok(tools, "book_appointment", **{**BOOKING, "time": "9:30"})
    assert store.bookings()[0].start == time(9, 30)


def test_find_booking_says_when_a_booking_is_too_close_to_change(
    tools: Toolbox, clock: FixedClock
) -> None:
    ok(tools, "book_appointment", **BOOKING)
    [early] = ok(tools, "find_booking", phone=PHONE)["bookings"]
    assert early["can_change_by_phone"] is True and "why" not in early
    clock.at = london(2026, 12, 10, 8, 30)
    [late] = ok(tools, "find_booking", phone=PHONE)["bookings"]
    assert late["can_change_by_phone"] is False
    assert "less than 2 hours" in late["why"] and "take a message" in late["why"]


def test_the_letters_the_caller_spelled_win_over_a_read_back_of_the_word(
    store: BookingStore,
) -> None:
    # 12 December: the caller spelled "p e d a l", speech-to-text wrote the word as "Peddle",
    # and the receptionist read back P-E-D-D-L-E. A yes to that mustn't book it.
    said = [
        ("receptionist", "That's Zoe Padal, P-A-D-A-L. Is that right?"),
        ("caller", "No. The surname is p e d a l Peddle. The rest is right."),
        ("receptionist", "So it's Zoe Peddle, P-E-D-D-L-E. Shall I book that?"),
        ("caller", "Yes."),
    ]
    tools = Toolbox(store, spoken=lambda: said)
    wrong = {**BOOKING, "name": "Zoe Peddle", "surname_spelled": "P-E-D-D-L-E"}
    reason = refused(tools, "book_appointment", **wrong)
    assert reason.startswith("The caller spelled the surname P-E-D-A-L, not P-E-D-D-L-E.")
    assert nothing_changed(store)
    right = {**BOOKING, "name": "Zoe Pedal", "surname_spelled": "P-E-D-A-L"}
    assert ok(tools, "book_appointment", **right)["name"] == "Zoe Pedal"


def test_the_callers_latest_spelling_counts_and_their_first_name_isnt_it(
    store: BookingStore,
) -> None:
    said = [
        ("caller", "It's Mia Chainring, C-H-A-I-N-R-I-N."),
        ("receptionist", "Is that all of it?"),
        ("caller", "No, C-H-A-I-N-R-I-N-G. And my first name is M-I-A."),
    ]
    tools = Toolbox(store, spoken=lambda: said)
    args = {**BOOKING, "name": "Mia Chainring", "surname_spelled": "C-H-A-I-N-R-I-N-G"}
    assert ok(tools, "book_appointment", **args)["name"] == "Mia Chainring"


@pytest.mark.parametrize(
    "line",
    [
        "Lena Sprocket, L-E-N-A, S-P-R-O-C-K-E-T. My number is 01632 960204.",
        "That's S-P-R-O-C-K-E-T, and Lena is L-E-N-A.",
        "l e n a s p r o c k e t",
    ],
)
def test_a_first_name_spelled_next_to_the_surname_isnt_part_of_it(
    store: BookingStore, line: str
) -> None:
    # 12 December, text run: the caller spelled both names in one line, and the check read
    # L-E-N-A-S-P-R-O-C-K-E-T as the surname, refusing the right spelling twice.
    said = [
        ("receptionist", "Could I take your full name and the best phone number?"),
        ("caller", line),
        ("receptionist", "The booking is under Lena Sprocket, S-P-R-O-C-K-E-T. Shall I book it?"),
        ("caller", "Yes, that's right, please book it."),
    ]
    tools = Toolbox(store, spoken=lambda: said)
    args = {**BOOKING, "name": "Lena Sprocket", "surname_spelled": "S-P-R-O-C-K-E-T"}
    assert ok(tools, "book_appointment", **args)["name"] == "Lena Sprocket"
    wrong = {**BOOKING, "name": "Lena Sprockit", "surname_spelled": "S-P-R-O-C-K-I-T"}
    assert refused(tools, "book_appointment", **wrong).startswith(
        "The caller spelled the surname S-P-R-O-C-K-E-T, not S-P-R-O-C-K-I-T."
    )


def test_a_read_back_the_caller_turns_down_isnt_a_confirmation(store: BookingStore) -> None:
    said = [
        ("caller", "Ada Sprocket, 07700 900123."),
        ("receptionist", "That's S-P-R-O-C-K-E-T. Is that right?"),
        ("caller", "No, that's not right."),
    ]
    tools = Toolbox(store, spoken=lambda: said)
    assert refused(tools, "book_appointment", **BOOKING) == SPELL_IT_FIRST


def test_a_number_ends_a_run_of_letters() -> None:
    assert spelled_runs("My reference is Q B 1 0 0 0 1, and I'm S-P-O-K-E") == ["QB", "SPOKE"]
    assert spelled_runs("A W 1 4 Q B") == ["AW", "QB"]


def test_no_hand_over_for_words_that_stop_partway_unless_the_caller_asked(
    store: BookingStore,
) -> None:
    # 12 December: "That's b o..." was a spelling cut short, and it was put through as "other".
    said = [("receptionist", "Could you spell your surname?"), ("caller", "That's b o...")]
    tools = Toolbox(store, spoken=lambda: said)
    reason = refused(tools, "transfer_to_person", reason="other", summary="Partway through.")
    assert reason.startswith("The caller's last words stop partway (\"That's b o...\")")
    assert tools.handover is None
    asked = ok(tools, "transfer_to_person", reason="asked for a person", summary="Wants Megan.")
    assert asked["transferring"] is True
    assert stops_partway("the surname is c a") and not stops_partway("It's B-R-A-K-E.")
