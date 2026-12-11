"""The simulated line and caller of the voice runs: playback in real time, marks back as it is
reached, clear, a caller who gives up when nobody answers, and what happens when a line of the
caller's own can't be said."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import cast

from callbook.audio import BROWSER
from callbook.business import Business
from callbook.caller import Line, SaidLine, VoiceCaller
from callbook.caller_brain import CallerFacts, FollowUps, Said
from callbook.scripts import load_scripts
from callbook.session import CallSession
from callbook.speak import SpeakError
from callbook.spend import BudgetStop

CALLS = Path(__file__).resolve().parents[1] / "eval" / "calls"


class Session:
    """What the line and the caller need of a call session."""

    def __init__(self) -> None:
        self.marks: list[str] = []
        self.audio_bytes = 0
        self.replies = 1
        self.ended_by = ""

    async def mark(self, name: str) -> None:
        self.marks.append(name)

    async def audio(self, chunk: bytes) -> None:
        self.audio_bytes += len(chunk)

    def hang_up(self) -> None:
        self.ended_by = self.ended_by or "caller hung up"


def test_marks_come_back_when_playback_reaches_them() -> None:
    async def go() -> tuple[Line, Session, list[str]]:
        line = Line(BROWSER, speed=10.0)
        session = Session()
        line.session = cast(CallSession, session)
        await line.send_event({"type": "turn", "text": "Hi"})
        await line.send_event({"type": "agent", "reply": 2, "text": "Hello."})
        await line.send_audio(bytes(BROWSER.bytes_per_second))  # one second of audio
        await line.send_mark("2.0")
        await line.send_mark("2.end")
        early = list(session.marks)
        await asyncio.sleep(0.15)  # a tenth of a second at ten times speed, and some
        return line, session, early

    line, session, early = asyncio.run(go())
    assert early == [] and session.marks == ["2.0", "2.end"]
    assert set(line.first_audio) == {2} and line.turn_replies == {2}
    assert line.played_after(1) == 2 and line.audio_after(1, answers_only=True) == 2
    assert line.played[2] >= line.first_audio[2]


def test_a_reply_carried_on_after_a_barge_in_counts_as_an_answer() -> None:
    async def go() -> Line:
        line = Line(BROWSER)
        line.session = cast(CallSession, Session())
        await line.send_event({"type": "turn", "text": "Hi"})  # reply 2 answers it
        await line.send_event({"type": "resumed", "reply": 3})  # and 3 carries 2 on
        return line

    assert asyncio.run(go()).turn_replies == {2, 3}


def test_a_clear_sends_back_waiting_marks_at_once_as_not_played() -> None:
    async def go() -> tuple[Line, Session]:
        line = Line(BROWSER)
        session = Session()
        line.session = cast(CallSession, session)
        await line.send_event({"type": "agent", "reply": 1, "text": "Thanks for calling."})
        await line.send_audio(bytes(BROWSER.bytes_per_second * 5))
        await line.send_mark("1.0")
        await line.send_mark("1.end")
        await line.clear()
        await asyncio.sleep(0)
        return line, session

    line, session = asyncio.run(go())
    assert session.marks == ["1.0", "1.end"]
    assert line.played == {}  # dropped, not heard
    assert line.turn_replies == set()  # the greeting is a fixed line, not an answer


def test_after_the_call_marks_go_nowhere() -> None:
    async def go() -> Session:
        line = Line(BROWSER)
        session = Session()
        line.session = cast(CallSession, session)
        await line.send_audio(bytes(640))
        await line.send_mark("1.end")
        line.hang_up()
        await asyncio.sleep(0.05)
        return session

    assert asyncio.run(go()).marks == []


def test_a_caller_nobody_answers_gives_up_and_hangs_up(business: Business) -> None:
    [script] = [s for s in load_scripts(CALLS, business) if s.id == "handover-asks-for-person"]

    async def go() -> tuple[VoiceCaller, Session]:
        line = Line(BROWSER, speed=50.0)
        session = Session()
        caller = VoiceCaller(
            script,
            {1: (bytes(640), None)},
            line,
            cast(CallSession, session),
            wait_limit=0.3,
            speed=50.0,
        )
        await caller.run()
        return caller, session

    caller, session = asyncio.run(go())
    assert caller.report.gave_up and session.ended_by == "caller hung up"
    assert session.audio_bytes > 0  # the microphone sent silence all the while


def test_a_lines_wait_is_from_its_last_word_to_the_first_sound() -> None:
    said = SaidLine(turn=1, at_bytes=0, size=640, speech_ends=0.01)
    assert said.wait_ms is None
    said.finished_at, said.answered_at = 10.0, 10.85
    assert said.wait_ms == 850.0


class Spells:
    """A caller's model with one thing to say."""

    async def answer(self, facts: CallerFacts, said: Said, next_line: str | None) -> str | None:
        return "P-E-D-A-L."


def voice_caller(business: Business, failure: Exception) -> tuple[VoiceCaller, Session]:
    [script] = [s for s in load_scripts(CALLS, business) if s.id == "book-basic-service-thursday"]

    async def synthesize(text: str) -> tuple[bytes, float | None]:
        raise failure

    session = Session()
    caller = VoiceCaller(
        script,
        {},
        Line(BROWSER),
        cast(CallSession, session),
        follow=FollowUps(Spells(), CallerFacts(wants="a service", name="Zoe Pedal")),
        synthesize=synthesize,
    )
    return caller, session


def test_a_line_of_their_own_that_aura_cant_say_falls_back_to_the_fixed_line(
    business: Business,
) -> None:
    caller, session = voice_caller(business, SpeakError("Aura said HTTP 503"))
    assert asyncio.run(caller._follow_up("How do you spell it?", "Yes please.")) is True
    assert caller.report.problems == [
        "a line of the caller's own couldn't be said: Aura said HTTP 503"
    ]
    assert not caller.ended.is_set() and session.ended_by == ""


def test_the_spend_cap_on_a_line_of_their_own_ends_the_call(business: Business) -> None:
    caller, session = voice_caller(business, BudgetStop("stopped before a deepgram request"))
    assert asyncio.run(caller._follow_up("How do you spell it?", "Yes please.")) is False
    assert isinstance(caller.error, BudgetStop)
    assert caller.ended.is_set() and session.ended_by == "caller hung up"
