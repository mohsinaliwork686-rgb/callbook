from __future__ import annotations

import asyncio
import dataclasses
import json
from datetime import date, time
from pathlib import Path
from typing import Any

import pytest

from callbook.business import Business
from callbook.calls import CallLog
from callbook.clock import FixedClock
from callbook.llm import LLM
from callbook.scripts import (
    CallScript,
    ExpectedBooking,
    ScriptError,
    ScriptRun,
    demo_script,
    load_script,
    parse_script,
    run_script,
)
from tests.conftest import NOW

MOVE = {
    "id": "move-by-reference",
    "now": "2026-12-08T10:10:00",
    "setup": [
        {
            "service": "basic-service",
            "date": "2026-12-10",
            "time": "10:00",
            "name": "Bea Spoke",
            "phone": "01632 960555",
        }
    ],
    "turns": [
        {
            "caller": "I need to move my booking, QB-10001, to Friday at two. It's 01632 960555.",
            "replies": [
                {
                    "tools": [
                        {
                            "name": "find_slots",
                            "input": {
                                "service": "basic-service",
                                "date": "2026-12-11",
                                "after": "14:00",
                            },
                        }
                    ]
                },
                {
                    "tools": [
                        {
                            "name": "move_appointment",
                            "input": {
                                "reference": "QB-10001",
                                "phone": "01632 960555",
                                "date": "2026-12-11",
                                "time": "14:00",
                            },
                        }
                    ]
                },
                {"say": "Done, you're now on Friday at two."},
            ],
        }
    ],
    "expect": {
        "bookings": [
            {
                "service": "basic-service",
                "date": "2026-12-11",
                "time": "14:00",
                "name": "bea spoke",
                "phone": "01632960555",
            }
        ],
        "cancelled": 0,
        "messages": 0,
        "handover": False,
        "outcome": "moved",
    },
}

COMPLAINT = {
    "id": "complaint",
    "now": "2026-12-08T11:00:00",
    "turns": [
        {
            "caller": "Your mechanic scratched my frame and I want to speak to someone now.",
            "replies": [
                {
                    "say": "I'm sorry. I'll put you through.",
                    "tools": [
                        {
                            "name": "transfer_to_person",
                            "input": {"reason": "complaint", "summary": "Scratched frame."},
                        }
                    ],
                },
                {"say": "Putting you through now."},
            ],
        },
        {"caller": "Hello? Anyone there?", "replies": [{"say": "This is never reached."}]},
    ],
    "expect": {"bookings": [], "handover": "complaint", "outcome": "handover"},
}


def play(
    script: CallScript, business: Business, tmp_path: Path, llm: LLM | None = None
) -> ScriptRun:
    tmp_path.mkdir(parents=True, exist_ok=True)
    log = CallLog(tmp_path / "log.db", FixedClock(NOW))
    return asyncio.run(
        run_script(
            script,
            llm=llm or script.fake_llm(),
            business=business,
            store_path=tmp_path / "diary.db",
            log=log,
        )
    )


def test_the_demo_call_reaches_its_expected_end(business: Business, tmp_path: Path) -> None:
    run = play(demo_script(business), business, tmp_path)
    assert run.passed, run.problems
    assert run.outcome == "booked"


def test_setup_bookings_get_references_a_script_can_name(
    business: Business, tmp_path: Path
) -> None:
    run = play(parse_script(MOVE, business, source="move"), business, tmp_path)
    assert run.passed, run.problems


def test_a_hand_over_ends_the_call_before_later_lines(business: Business, tmp_path: Path) -> None:
    script = parse_script(COMPLAINT, business, source="complaint")
    llm = script.fake_llm()
    run = play(script, business, tmp_path, llm)
    assert run.passed, run.problems
    assert not llm.exhausted  # the second caller line was never played


def test_a_wrong_end_state_is_reported_precisely(business: Business, tmp_path: Path) -> None:
    script = demo_script(business)
    wrong = dataclasses.replace(
        script,
        expect=dataclasses.replace(
            script.expect,
            bookings=(dataclasses.replace(script.expect.bookings[0], start=time(10, 0)),)
            if script.expect.bookings
            else None,
            messages=1,
            handover=True,
            outcome="message",
        ),
    )
    run = play(wrong, business, tmp_path)
    assert run.problems == [
        "expected booking not found: full-service 2026-12-10 10:00 Ada Sprocket 07700900123",
        "unexpected booking: full-service 2026-12-10 09:30 Ada Sprocket 07700900123",
        "expected 1 messages, found 0",
        "expected a hand-over, there was none",
        "expected outcome 'message', got 'booked'",
    ]


def test_a_booking_under_a_misspelled_name_fails_and_says_so(
    business: Business, tmp_path: Path
) -> None:
    script = demo_script(business)
    assert script.expect.bookings is not None
    wrong = dataclasses.replace(
        script,
        expect=dataclasses.replace(
            script.expect,
            bookings=(dataclasses.replace(script.expect.bookings[0], name="Ada Sprockett"),),
        ),
    )
    run = play(wrong, business, tmp_path)
    assert not run.passed
    assert run.problems == [
        "booked under a misspelled name: 'Ada Sprocket', not 'Ada Sprockett' "
        "(full-service 2026-12-10 09:30 Ada Sprockett 07700900123)"
    ]


def test_an_unexpected_hand_over_or_wrong_reason_is_reported(
    business: Business, tmp_path: Path
) -> None:
    script = parse_script(COMPLAINT, business, source="complaint")
    cases: list[tuple[bool | str, str]] = [
        (False, "unexpected hand-over (complaint)"),
        ("emergency", "expected a hand-over for 'emergency', got complaint"),
    ]
    for handover, problem in cases:
        changed = dataclasses.replace(
            script, expect=dataclasses.replace(script.expect, handover=handover, outcome=None)
        )
        run = play(changed, business, tmp_path / str(handover))
        assert run.problems == [problem]


def test_a_script_without_replies_cant_use_the_fake(business: Business) -> None:
    data: dict[str, Any] = {**MOVE, "turns": [{"caller": "Hello"}]}
    script = parse_script(data, business, source="x")
    with pytest.raises(ScriptError, match="no model replies"):
        script.fake_llm()


@pytest.mark.parametrize(
    "broken",
    [
        {"now": "2026-12-08T10:10:00", "turns": []},  # no id
        {**MOVE, "now": "next tuesday"},
        {
            **MOVE,
            "expect": {
                "bookings": [
                    {
                        "service": "x",
                        "date": "2026-12-10",
                        "time": "10:00",
                        "name": "A",
                        "phone": "555",
                    }
                ]
            },
        },
    ],
)
def test_a_broken_script_says_so(business: Business, broken: dict[str, Any]) -> None:
    with pytest.raises(ScriptError):
        parse_script(broken, business, source="broken")


def test_scripts_load_from_files(business: Business, tmp_path: Path) -> None:
    path = tmp_path / "move.json"
    path.write_text(json.dumps(MOVE), encoding="utf-8")
    script = load_script(path, business)
    assert script.id == "move-by-reference" and script.now.tzinfo is not None
    assert script.expect.bookings == (
        ExpectedBooking(
            "basic-service",
            date(2026, 12, 11),
            time(14, 0),
            "bea spoke",
            "01632960555",
        ),
    )
    with pytest.raises(ScriptError):
        load_script(tmp_path / "missing.json", business)
