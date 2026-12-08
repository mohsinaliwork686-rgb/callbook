from __future__ import annotations

from pathlib import Path

import pytest

from callbook.calls import CallLog, describe_call, describe_calls, money
from callbook.clock import FixedClock
from callbook.llm import Usage


class Ticks:
    """A monotonic clock that moves 0.25 s every time it is read."""

    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        self.t += 0.25
        return self.t


@pytest.fixture
def log(db_path: Path, clock: FixedClock) -> CallLog:
    return CallLog(db_path, clock, monotonic=Ticks())


def test_a_call_is_logged_event_by_event(log: CallLog) -> None:
    call = log.start("text")
    call.agent_said("Thanks for calling.")
    call.stage("turn_start")
    call.caller_said("Can I book a service?")
    call.stage("first_text")
    call.model_call(
        model="claude-haiku-5-5",
        usage=Usage(2_000, 50, 0, 1_500),
        stop_reason="tool_use",
        first_text_ms=400.0,
        total_ms=900.0,
    )
    call.tool_ran("find_slots", {"service": "basic-service"}, {"free_times": ["09:00"]}, True, 3.2)
    call.end("booked")

    record = log.get(call.id)
    assert record is not None and record.outcome == "booked" and record.ended_at
    assert [e.kind for e in record.events] == [
        "agent",
        "stage",
        "caller",
        "stage",
        "model",
        "tool",
        "stage",
    ]
    assert [e.seq for e in record.events] == list(range(1, 8))
    times = [e.t_ms for e in record.events]
    assert times == sorted(times) and times[0] == 250.0
    assert record.turn_latencies() == [500.0]


def test_totals_and_cost_come_from_the_events(log: CallLog) -> None:
    call = log.start("browser")
    call.model_call(
        model="claude-haiku-5-5",
        usage=Usage(10_000, 500),
        stop_reason="end_turn",
        first_text_ms=None,
        total_ms=1.0,
    )
    call.model_call(
        model="claude-haiku-5-5",
        usage=Usage(200, 100, 3_000, 1_000),
        stop_reason="end_turn",
        first_text_ms=None,
        total_ms=1.0,
    )
    call.speech(stt_seconds=60, tts_characters=600, tts_voice="aura-2-thalia-en")
    record = log.get(call.id)
    assert record is not None
    t = record.totals
    assert t.model_calls == 2 and t.usage == Usage(10_200, 600, 3_000, 1_000)
    assert t.model_cost == pytest.approx(0.00125 + 0.000225)
    assert t.speech_cost == pytest.approx(0.0048 + 0.018)
    assert t.phone_cost == 0.0
    assert t.total_cost == pytest.approx(0.00125 + 0.000225 + 0.0048 + 0.018)


def test_an_unpriced_model_makes_the_cost_unknown_not_zero(log: CallLog) -> None:
    call = log.start("text")
    call.model_call(
        model="scripted",
        usage=Usage(1_000, 10),
        stop_reason="end_turn",
        first_text_ms=None,
        total_ms=1.0,
    )
    record = log.get(call.id)
    assert record is not None
    assert record.totals.model_cost is None and record.totals.total_cost is None
    assert money(record.totals.total_cost) == "unknown"


def test_a_phone_call_adds_the_line_and_stream_minutes(log: CallLog) -> None:
    call = log.start("phone", caller="07700900123")
    for _ in range(239):
        call.stage("tick")
    call.end("answered")  # the 240th event, at 240 x 0.25 s = 60 s
    record = log.get(call.id)
    assert record is not None and record.caller == "07700900123"
    assert record.totals.phone_cost == pytest.approx(0.0144)


def test_an_ended_call_takes_no_more_events(log: CallLog) -> None:
    call = log.start("text")
    call.end("answered")
    call.end("booked")  # a second end is ignored
    with pytest.raises(RuntimeError, match="has ended"):
        call.caller_said("hello?")
    record = log.get(call.id)
    assert record is not None and record.outcome == "answered"


def test_calls_are_found_by_a_prefix_and_listed_newest_first(log: CallLog) -> None:
    first, second = log.start("text"), log.start("browser")
    assert (record := log.get(first.id[:6])) is not None and record.id == first.id
    assert [r.id for r in log.recent()] == [second.id, first.id]
    assert log.get("nope") is None


def test_an_unknown_channel_is_refused(log: CallLog) -> None:
    with pytest.raises(ValueError, match="channel"):
        log.start("fax")


def test_a_call_reads_as_text(log: CallLog) -> None:
    call = log.start("text")
    call.agent_said("Thanks for calling Quillbrook Cycles.")
    call.stage("turn_start")
    call.caller_said("Can you fit tyres?")
    call.tool_ran(
        "find_slots",
        {"service": "tyre fitting"},
        {"error": "There's no service called 'tyre fitting'."},
        False,
        1.0,
    )
    call.stage("first_text")
    call.agent_said("Sorry, we don't", interrupted=True)
    call.handover("not covered by the notes", "Asked about tyres.", "the workshop desk")
    call.end("handover")
    record = log.get(call.id)
    assert record is not None
    text = describe_call(record)
    assert "receptionist  Thanks for calling Quillbrook Cycles." in text
    assert "caller        Can you fit tyres?" in text
    assert "refused: There's no service called 'tyre fitting'." in text
    assert "Sorry, we don't  (interrupted)" in text
    assert "hand-over     to the workshop desk (not covered by the notes)" in text
    assert "time to first text, per turn: 0.75s" in text
    assert describe_calls(log.recent()).startswith(call.id)
    assert describe_calls([]) == "No calls yet."
