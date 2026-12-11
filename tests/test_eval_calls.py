"""The 30 scripted calls in eval/calls, run through the real engine, tools and store with each
script's own model replies, as CI runs them. Thursday runs the same files against Claude."""

from __future__ import annotations

import asyncio
import dataclasses
import json
from collections import Counter
from pathlib import Path

import pytest

from callbook.business import Business
from callbook.caller_brain import parse_facts
from callbook.calls import CallLog
from callbook.clock import FixedClock
from callbook.llm import LLM, ScriptedLLM, ScriptedReply
from callbook.scripts import CallScript, ScriptRun, load_script, run_script
from callbook.store import normalize_phone
from tests.conftest import NOW

CALLS = Path(__file__).resolve().parents[1] / "eval" / "calls"
PATHS = sorted(CALLS.glob("*.json"))


def play(
    script: CallScript, business: Business, tmp_path: Path, llm: LLM | None = None
) -> ScriptRun:
    return asyncio.run(
        run_script(
            script,
            llm=llm or script.fake_llm(),
            business=business,
            store_path=tmp_path / "diary.db",
            log=CallLog(tmp_path / "log.db", FixedClock(NOW)),
        )
    )


def load(name: str, business: Business) -> CallScript:
    [path] = [p for p in PATHS if p.stem.endswith(name)]
    return load_script(path, business)


def test_thirty_calls_in_the_planned_mix(business: Business) -> None:
    scripts = [load_script(p, business) for p in PATHS]
    assert len(scripts) == 30
    assert Counter(s.category for s in scripts) == {
        "booking": 10,
        "move": 4,
        "cancel": 3,
        "answered": 3,
        "not covered": 4,
        "handover": 3,
        "emergency": 1,
        "spam": 1,
        "silence": 1,
    }
    ids = [s.id for s in scripts]
    assert len(set(ids)) == 30
    assert all(p.stem.split("-", 1)[1] == s.id for p, s in zip(PATHS, scripts, strict=True))
    for script in scripts:
        # Every call is judged on the diary and the outcome, never on the wording.
        assert script.expect.bookings is not None, script.id
        assert script.expect.outcome is not None, script.id
        assert script.description, script.id


def test_every_caller_but_the_robocall_and_the_silence_knows_their_facts(
    business: Business,
) -> None:
    scripts = [load_script(p, business) for p in PATHS]
    assert [s.id for s in scripts if s.caller is None] == ["spam-robocall", "silence"]
    for script in (s for s in scripts if s.category == "booking"):
        facts = script.caller
        assert facts is not None and facts.phone is not None and facts.spelling, script.id
        # The booking the call makes is under the caller's name and number.
        [made] = [b for b in script.expect.bookings or () if b.name == facts.name]
        assert made.phone == normalize_phone(facts.phone), script.id


def test_a_spelling_that_isnt_the_callers_name_is_refused() -> None:
    with pytest.raises(ValueError, match="isn't the name"):
        parse_facts({"name": "Zoe Pedal", "spelling": "P-A-D-A-L", "wants": "a booking"})
    with pytest.raises(ValueError, match="unknown caller fact 'mood'"):
        parse_facts({"wants": "a booking", "mood": "cross"})
    assert parse_facts({"wants": "to ask"}).text() == "Wants: to ask"


@pytest.mark.parametrize("path", PATHS, ids=lambda p: p.stem)
def test_each_call_reaches_its_end_state(path: Path, business: Business, tmp_path: Path) -> None:
    script = load_script(path, business)
    llm = script.fake_llm()
    run = play(script, business, tmp_path, llm)
    assert run.passed, run.problems
    assert llm.exhausted or script.expect.handover, "every scripted reply is used"


def test_a_guess_where_the_notes_are_silent_is_a_failure(
    business: Business, tmp_path: Path
) -> None:
    script = load("not-covered-stock", business)
    guess = ScriptedLLM.of(
        [ScriptedReply("Yes, we've got two in stock."), ScriptedReply("You're welcome.")]
    )
    run = play(script, business, tmp_path, guess)
    assert run.problems == ["expected outcome 'message' or 'handover', got 'answered'"]


def test_talking_over_a_reply_gives_the_model_only_what_was_heard(
    business: Business, tmp_path: Path
) -> None:
    script = load("book-caller-interrupts", business)
    llm = script.fake_llm()
    assert play(script, business, tmp_path, llm).passed
    # The reply was cut while it streamed, so the history has the six words heard, as the
    # model's own turn, then what the caller said over it.
    after = llm.requests[2].messages  # the first request after the caller cut in
    assert after[-2] == {"role": "assistant", "content": "On Thursday I have nine, half"}
    assert after[-1] == {
        "role": "user",
        "content": "Sorry, actually Friday would be better. Friday at two?",
    }


def test_silence_never_reaches_the_model(business: Business, tmp_path: Path) -> None:
    script = load("silence", business)
    llm = script.fake_llm()
    run = play(script, business, tmp_path, llm)
    assert run.passed and run.outcome == "silence" and llm.requests == []


def test_an_interruption_count_must_be_a_whole_number(business: Business, tmp_path: Path) -> None:
    data = json.loads(PATHS[0].read_text())
    data["turns"][0]["interrupt_after_words"] = "six"
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="whole number"):
        load_script(path, business)


def test_a_cut_that_never_comes_leaves_the_reply_whole(business: Business, tmp_path: Path) -> None:
    script = load("book-basic-service-thursday", business)
    turns = list(script.turns)
    turns[0] = dataclasses.replace(turns[0], interrupt_after_words=500)
    run = play(dataclasses.replace(script, turns=tuple(turns)), business, tmp_path)
    assert run.passed
