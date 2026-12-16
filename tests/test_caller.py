"""The simulated line and caller of the voice runs: playback in real time, marks back as it is
reached, clear, a caller who gives up when nobody answers, and what happens when a line of the
caller's own can't be said."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any, cast

from callbook.audio import BROWSER
from callbook.brain import Conversation
from callbook.business import Business
from callbook.caller import Line, Made, OwnLine, SaidLine, VoiceCaller
from callbook.caller_brain import CallerFacts, FollowUps, Said
from callbook.calls import CallLog
from callbook.clock import FixedClock
from callbook.listen import CallerFinished, Words
from callbook.llm import ScriptedLLM, ScriptedReply
from callbook.scripts import load_scripts
from callbook.session import BROKE_UP_AGAIN, BROKE_UP_HELP, CallSession
from callbook.speak import FakeSpeaker, SpeakError
from callbook.spend import BudgetStop
from callbook.store import BookingStore
from callbook.voices import word_after_spelling
from tests.session_kit import QueueListener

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


def reply_that_stops(line: Line, *, written_after: float = 0.0) -> Any:
    """Reply 2 to the caller's words: one second of its audio (a tenth of a second at the line's
    ten times speed), and then nothing, with no end mark. Its words are written `written_after`
    seconds after the audio has come, or at once."""

    async def go() -> None:
        await line.send_event({"type": "turn", "text": "A basic service, please."})
        await line.send_event({"type": "agent", "reply": 2, "text": "Shall I book that?"})
        if not written_after:
            await line.send_event({"type": "written", "reply": 2})
        await line.send_audio(bytes(BROWSER.bytes_per_second))
        await line.send_mark("2.0")
        if written_after:
            await asyncio.sleep(written_after)
            await line.send_event({"type": "written", "reply": 2})

    return go()


def test_a_reply_whose_audio_stops_counts_as_finished_once_it_has_gone_quiet() -> None:
    # 12 December, third run: the read-back's audio stalled, its end mark never came, and the
    # caller waited the whole 45 s and gave up on the question.
    async def go() -> tuple[Line, float, float]:
        line = Line(BROWSER, speed=10.0, quiet_gap=2.0)  # 0.2 s at ten times speed
        line.session = cast(CallSession, Session())
        started = time.perf_counter()
        await reply_that_stops(line)
        assert await line.until(lambda: line.played_after(1) is not None, 2.0)
        return line, started, time.perf_counter()

    line, started, finished = asyncio.run(go())
    assert line.played_after(1) == 2 and set(line.gone_quiet) == {2}
    # Finished once the audio had played (0.1 s) and the line stayed quiet (0.2 s more), and
    # counted from when the quiet began, as a reply that finished playing is.
    assert 0.27 < finished - started < 0.6
    assert line.played[2] == line.gone_quiet[2]
    assert 0.08 < line.played[2] - started < 0.2
    assert not line.playing(2) and 2 not in line.sent


def test_the_quiet_counts_only_once_the_replys_words_are_all_written() -> None:
    # The model still writing (waiting on a tool, say) after the first sentence is no stall.
    async def go() -> tuple[Line, float]:
        line = Line(BROWSER, speed=10.0, quiet_gap=2.0)
        line.session = cast(CallSession, Session())
        started = time.perf_counter()
        writing = asyncio.create_task(reply_that_stops(line, written_after=0.4))
        assert await line.until(lambda: line.played_after(1) is not None, 2.0)
        await writing
        return line, time.perf_counter() - started

    line, took = asyncio.run(go())
    assert set(line.gone_quiet) == {2} and 0.58 < took < 0.9


def test_a_reply_cut_off_by_a_clear_never_counts_as_finished() -> None:
    async def go() -> Line:
        line = Line(BROWSER, speed=10.0, quiet_gap=1.0)
        line.session = cast(CallSession, Session())
        await reply_that_stops(line)
        await line.clear()  # the caller talked over it
        await asyncio.sleep(0.3)
        return line

    line = asyncio.run(go())
    assert line.played == {} and line.gone_quiet == {}


def test_audio_still_coming_however_slowly_keeps_the_caller_waiting_past_the_limit() -> None:
    # 12 December, third run: the read-back's audio came at about a third of the speed it plays,
    # and the caller gave up 45 s after its words were written, while it was still coming.
    async def go() -> tuple[bool, Line, float]:
        line = Line(BROWSER, speed=10.0, quiet_gap=20.0)
        line.session = cast(CallSession, Session())
        await line.send_event({"type": "agent", "reply": 2, "text": "Shall I book that?"})
        await line.send_event({"type": "written", "reply": 2})

        async def trickle() -> None:
            for _ in range(6):
                await line.send_audio(bytes(BROWSER.bytes_per_second // 2))
                await asyncio.sleep(0.1)
            await line.send_mark("2.end")

        started = time.perf_counter()
        coming = asyncio.create_task(trickle())
        ok = await line.until(lambda: line.played_after(1) is not None, 0.25)
        await coming
        return ok, line, time.perf_counter() - started

    ok, line, took = asyncio.run(go())
    assert ok and line.played_after(1) == 2 and line.gone_quiet == {}
    assert took > 0.5  # twice the limit, and it was still waiting for the end


def test_a_reply_whose_audio_comes_slower_than_it_plays_is_noted() -> None:
    # 12 December, third run: the read-back's audio came at about a third of the speed it
    # plays; the results said nothing of it, and the calls read as the receptionist's failures.
    async def go() -> Line:
        line = Line(BROWSER, speed=10.0)
        line.session = cast(CallSession, Session())
        second = BROWSER.bytes_per_second
        await line.send_event({"type": "agent", "reply": 2, "text": "Thanks. Shall I book it?"})
        await line.send_audio(bytes(second))  # all at once: 0.1 s to play at ten times speed
        await line.send_mark("2.0")
        for _ in range(4):  # a second of audio over 0.3 s, three times as long as it plays
            await line.send_audio(bytes(second // 4))
            await asyncio.sleep(0.1)
        await line.send_mark("2.1")
        await line.send_mark("2.end")
        await line.send_event({"type": "agent", "reply": 3, "text": "Booked."})
        for _ in range(2):  # four seconds, in two halves 0.03 s apart: faster than it plays
            await line.send_audio(bytes(second * 2))
            await asyncio.sleep(0.03)
        await line.send_mark("3.end")
        return line

    assert asyncio.run(go()).slow == {2}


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


def follow_up(caller: VoiceCaller, reply: str = "How do you spell it?") -> bool:
    """A line of the caller's own for an answer that has just played, as far as it goes."""

    async def go() -> bool:
        own = caller._own_line([("receptionist", reply)], reply, "Yes please.", 2)
        return await caller._follow_up(own, "Yes please.")

    return asyncio.run(go())


def test_a_line_of_their_own_that_aura_cant_say_falls_back_to_the_fixed_line(
    business: Business,
) -> None:
    caller, session = voice_caller(business, SpeakError("Aura said HTTP 503"))
    assert follow_up(caller) is True
    assert caller.report.problems == [
        "a line of the caller's own couldn't be said: Aura said HTTP 503"
    ]
    assert not caller.ended.is_set() and session.ended_by == ""


def test_the_spend_cap_on_a_line_of_their_own_ends_the_call(business: Business) -> None:
    caller, session = voice_caller(business, BudgetStop("stopped before a deepgram request"))
    assert follow_up(caller) is False
    assert isinstance(caller.error, BudgetStop)
    assert caller.ended.is_set() and session.ended_by == "caller hung up"


class Slow:
    """A caller's model that takes its time over each answer, as on a slow connection."""

    def __init__(self, seconds: float) -> None:
        self.seconds = seconds
        self.asked_at: list[float] = []

    async def answer(self, facts: CallerFacts, said: Said, next_line: str | None) -> str | None:
        self.asked_at.append(time.perf_counter())
        await asyncio.sleep(self.seconds)
        return "P-E-D-A-L."


def slow_caller(
    business: Business, seconds: float, *, own_line_seconds: float = 5.0
) -> tuple[VoiceCaller, Session, Slow]:
    [script] = [s for s in load_scripts(CALLS, business) if s.id == "book-basic-service-thursday"]
    brain = Slow(seconds)

    async def synthesize(text: str) -> tuple[bytes, float | None]:
        return bytes(640), None

    session = Session()
    caller = VoiceCaller(
        script,
        {},
        Line(BROWSER, speed=10.0),
        cast(CallSession, session),
        follow=FollowUps(brain, CallerFacts(wants="a service", name="Zoe Pedal")),
        synthesize=synthesize,
        own_line_seconds=own_line_seconds,
    )
    caller.line.session = cast(CallSession, session)
    return caller, session, brain


def test_a_line_not_ready_in_time_gives_way_to_the_fixed_line(business: Business) -> None:
    # 12 December: a line of the caller's own took 24 s, the receptionist asked twice whether
    # anyone was there, and the call ended for silence before it was said.
    caller, session, brain = slow_caller(business, 1.0, own_line_seconds=0.1)
    started = time.perf_counter()
    assert follow_up(caller) is True
    assert time.perf_counter() - started < 0.5  # not waited for
    assert caller.report.problems == [
        "a line of the caller's own wasn't ready 0.1 s after the answer ended (still at the "
        "caller's model); the fixed line went instead"
    ]
    assert caller.report.lines == [] and not caller.ended.is_set()


def test_a_line_ready_only_after_the_call_ended_is_never_said(business: Business) -> None:
    caller, session, brain = slow_caller(business, 0.3)

    async def go() -> bool:
        own = caller._own_line([], "Is that right?", "Yes please.", 2)
        asyncio.get_running_loop().call_later(0.05, caller.ended.set)
        return await caller._follow_up(own, "Yes please.")

    started = time.perf_counter()
    assert asyncio.run(go()) is False
    assert time.perf_counter() - started < 0.25  # the end of the call stopped the wait
    assert caller.report.lines == [] and caller.report.problems == []


def test_the_caller_starts_on_their_line_once_the_answers_words_are_written(
    business: Business,
) -> None:
    # 12 December, second run: started only once the answer's audio had all come, on a slow
    # connection under a second before it finished playing, though its words were written 10 to
    # 25 seconds before.
    caller, session, brain = slow_caller(business, 0.05)
    said = SaidLine(turn=1, at_bytes=0, size=640, speech_ends=None)
    said.replies_before = 1

    async def speak_it() -> None:
        await asyncio.sleep(0.1)  # the audio comes well after the words
        await caller.line.send_audio(bytes(BROWSER.bytes_per_second * 3))  # 0.3 s at 10x speed
        await caller.line.send_mark("2.end")

    async def go() -> tuple[bool, Made]:
        line = caller.line
        await line.send_event({"type": "turn", "text": "A basic service, please."})
        await line.send_event({"type": "agent", "reply": 2, "text": "How do you spell it?"})
        await line.send_event({"type": "written", "reply": 2})
        speaking = asyncio.create_task(speak_it())
        heard, own = await caller._hear_answer(said, "Yes please.", think=True)
        await speaking
        assert own is not None and own.reply == 2
        made = await own.task
        assert made is not None
        return heard, made

    heard, made = asyncio.run(go())
    assert heard and caller.heard == [("receptionist", "How do you spell it?")]
    assert made.text == "P-E-D-A-L, Pedal."
    # Asked as soon as the words were written, before the audio had all come, and ready before
    # the answer finished playing.
    line = caller.line
    assert line.written[2] <= brain.asked_at[0] < line.sent[2]
    assert made.answered <= made.ready < line.played[2]


def own_line_with_no_fixed_line_left(
    caller: VoiceCaller, session: Session, *, prompt: bool = False
) -> tuple[bool, float | None]:
    """The last answer has just played and asked something; the caller's model is slow. With
    `prompt`, the receptionist asks if anyone's there while the line is being made. Returns what
    `_follow_up` did and when the caller's line was queued."""
    line = caller.line
    queued: list[float] = []

    async def receptionist_asks() -> None:
        await asyncio.sleep(0.05)
        session.replies = 3
        await line.send_event({"type": "agent", "reply": 3, "text": "Are you still there?"})
        await line.send_audio(bytes(BROWSER.bytes_per_second * 3))  # 0.3 s at 10x speed
        await line.send_mark("3.end")

    async def end_once_said() -> None:
        while not caller.report.lines or caller.report.lines[0].finished_at is None:
            await asyncio.sleep(0.005)
        queued.append(time.perf_counter())
        caller.ended.set()
        line.poke()

    async def go() -> bool:
        microphone = asyncio.create_task(caller._microphone())
        session.replies = 2  # the answer that has just played
        line.played[2] = time.perf_counter()
        caller._answer_ended = line.played[2]
        own = caller._own_line([], "How do you spell it?", None, 2)
        others = [asyncio.create_task(end_once_said())]
        if prompt:
            others.append(asyncio.create_task(receptionist_asks()))
        try:
            return await caller._follow_up(own, None)
        finally:
            for task in [microphone, *others]:
                task.cancel()
            await asyncio.gather(microphone, *others, return_exceptions=True)

    went_on = asyncio.run(go())
    return went_on, queued[0] if queued else None


def test_with_no_fixed_line_left_the_caller_waits_for_their_own_line(
    business: Business,
) -> None:
    # 12 December, second run: three calls ended with the caller hanging up on a question while
    # their line was still being made, as no fixed line was left to say instead.
    caller, session, brain = slow_caller(business, 0.2, own_line_seconds=0.05)
    caller.pause = 0.1
    went_on, said_at = own_line_with_no_fixed_line_left(caller, session, prompt=True)
    assert went_on is False and said_at is not None  # said, then the call ended
    [said] = caller.report.lines
    assert said.generated and said.text == "P-E-D-A-L, Pedal."
    assert said.late_ms is not None and said.late_ms >= 150
    assert said.model_ms is not None and said.model_ms >= 150
    assert said.speech_ms is not None and said.made_ms is not None
    assert [p.split(" s after")[0] for p in caller.report.problems] == [
        "a line of the caller's own was ready only 0.2"
    ]
    assert caller.report.problems[0].endswith("with no fixed line left, the caller waited for it")
    # Not over the receptionist asking if they were there, and with no pause on top.
    assert said_at >= caller.line.played[3]
    assert not caller.report.gave_up and session.ended_by == ""


def test_with_no_fixed_line_left_the_caller_waits_for_their_own_line_past_the_wait_limit(
    business: Business,
) -> None:
    # The question is still open while the call is up: the receptionist asks if anyone's there,
    # and in the end says goodbye, but the caller doesn't hang up on it.
    caller, session, brain = slow_caller(business, 0.4, own_line_seconds=0.05)
    caller.wait_limit = 0.1
    caller.pause = 0.0
    went_on, said_at = own_line_with_no_fixed_line_left(caller, session)
    assert went_on is False and said_at is not None  # said, then the call ended
    [said] = caller.report.lines
    assert said.text == "P-E-D-A-L, Pedal." and said.late_ms is not None and said.late_ms >= 350
    assert not caller.report.gave_up and session.ended_by == ""


def test_a_line_of_their_own_still_being_made_when_the_call_ends_is_handed_back(
    business: Business,
) -> None:
    caller, session, brain = slow_caller(business, 0.05, own_line_seconds=0.05)
    assert caller.follow is not None
    synthesize = caller.synthesize

    async def slow_aura(text: str) -> tuple[bytes, float | None]:
        await asyncio.sleep(1.0)
        assert synthesize is not None
        return await synthesize(text)

    caller.synthesize = slow_aura

    async def go() -> bool:
        caller.line.played[2] = time.perf_counter()
        own = caller._own_line([], "How do you spell it?", None, 2)
        asyncio.get_running_loop().call_later(0.2, caller.ended.set)
        return await caller._follow_up(own, None)

    started = time.perf_counter()
    assert asyncio.run(go()) is False
    assert time.perf_counter() - started < 0.6  # the end of the call stopped the wait
    assert caller.report.lines == [] and not caller.report.gave_up
    assert caller.follow.added == 0  # the model gave words, but they were never said


def test_a_line_not_ready_in_time_doesnt_count_against_the_limit(business: Business) -> None:
    # 12 December, third run: in book-closed-day and book-bad-phone-corrected a line that gave
    # way to the fixed line still counted, the limit was used up, and the read-back at the end
    # was never put to the caller's model: with no fixed line left, the caller hung up on it.
    caller, session, brain = slow_caller(business, 0.0, own_line_seconds=0.05)
    assert caller.follow is not None
    caller.follow.limit, caller.follow.closing = 1, 0

    async def slow_aura(text: str) -> tuple[bytes, float | None]:
        await asyncio.sleep(0.5)
        return bytes(640), None

    caller.synthesize = slow_aura
    assert follow_up(caller) is True  # the fixed line went
    assert caller.report.problems[0].endswith("(still at Aura); the fixed line went instead")
    assert caller.follow.added == 0 and caller.report.lines == []
    # So the model is still asked about the next question, as the line wasn't said.
    caller.report.problems.clear()
    caller.synthesize = None
    assert asyncio.run(caller.follow.answer([], "Shall I book that?", "Yes please.")) is not None
    assert caller.follow.added == 1


def test_with_no_fixed_line_left_a_line_aura_couldnt_say_is_asked_for_again(
    business: Business,
) -> None:
    caller, session, brain = slow_caller(business, 0.0, own_line_seconds=0.05)
    caller.pause = 0.0
    tries: list[str] = []

    async def flaky_aura(text: str) -> tuple[bytes, float | None]:
        tries.append(text)
        if len(tries) == 1:
            raise SpeakError("couldn't reach Aura: timed out")
        return bytes(640), None

    caller.synthesize = flaky_aura
    went_on, said_at = own_line_with_no_fixed_line_left(caller, session)
    assert said_at is not None and tries == ["P-E-D-A-L, Pedal."] * 2
    assert [said.text for said in caller.report.lines] == ["P-E-D-A-L, Pedal."]
    assert caller.report.problems == [
        "Aura couldn't say a line of the caller's own (couldn't reach Aura: timed out); it was "
        "asked again"
    ]


def test_the_pause_before_answering_counts_from_the_end_of_the_answer(
    business: Business,
) -> None:
    caller, session, brain = slow_caller(business, 0.0)
    caller.pause = 0.2

    async def paused(since: float) -> float:
        caller._answer_ended = time.perf_counter() - since
        started = time.perf_counter()
        await caller._pause()
        return time.perf_counter() - started

    assert asyncio.run(paused(0.0)) >= 0.15
    assert asyncio.run(paused(1.0)) < 0.05  # a caller who took a while to think has paused


def test_a_line_that_ends_in_a_spelling_says_the_word_after_it() -> None:
    # 12 December: Aura's audio for every added line that ended in spelled letters stopped
    # before the last of them ("B-R-A-K-E." was heard as "b o"); lines that went on didn't.
    assert word_after_spelling("My name is Omar Brake, that's B-R-A-K-E.") == (
        "My name is Omar Brake, that's B-R-A-K-E, Brake."
    )
    assert word_after_spelling("It's s p o k e") == "It's s p o k e, Spoke."
    for whole in ("S-P-O-K-E, spelled as in Spoke.", "Yes, that's right.", "That's plan B."):
        assert word_after_spelling(whole) == whole


class GreetingWontSpeak:
    """Aura on 12 December's move-by-reference call, its network down: the greeting can't be
    spoken, on either try; the line saying it broke up can."""

    def __init__(self) -> None:
        self.inner = FakeSpeaker(encoding="linear16", sample_rate=BROWSER.sample_rate)
        self.tries: list[str] = []

    async def speak(self, text: str) -> AsyncGenerator[bytes, None]:
        self.tries.append(text)
        if text != BROKE_UP_HELP:
            raise SpeakError("no audio for 5 seconds")
        async for chunk in self.inner.speak(text):
            yield chunk


def live_call(
    business: Business, db_path: Path, clock: FixedClock, voice: Any, llm: ScriptedLLM
) -> tuple[CallSession, QueueListener, Line, VoiceCaller]:
    """A real call session, on the caller's end of the line, with the scripted caller."""
    [script] = [s for s in load_scripts(CALLS, business) if s.id == "book-basic-service-thursday"]
    conversation = Conversation(
        business=business,
        store=BookingStore(db_path, business, clock),
        llm=llm,
        recorder=CallLog(db_path, clock).start("phone"),
        clock=clock,
    )
    listener = QueueListener()
    line = Line(BROWSER, speed=50.0)
    session = CallSession(conversation, listener, voice, line)
    line.session = session
    audio: dict[int, tuple[bytes, float | None]] = {
        n: (bytes(640), None) for n in range(1, len(script.turns) + 1)
    }
    caller = VoiceCaller(script, audio, line, session, speed=50.0, wait_limit=5.0)
    return session, listener, line, caller


def test_a_greeting_that_broke_up_is_answered_once_the_line_saying_so_has_played(
    business: Business, db_path: Path, clock: FixedClock
) -> None:
    voice = GreetingWontSpeak()
    session, _, line, caller = live_call(business, db_path, clock, voice, ScriptedLLM.of([]))

    async def go() -> None:
        call = asyncio.create_task(session.run())
        talking = asyncio.create_task(caller.run())
        await line.until(lambda: bool(caller.report.lines) or talking.done(), 5.0)
        caller.ended.set()
        session.hang_up()
        line.hang_up()
        await asyncio.gather(call, talking)

    asyncio.run(go())
    assert voice.tries[-1] == BROKE_UP_HELP and len(voice.tries) == 3
    # The caller took the line saying it broke up as the greeting, and said their first line.
    assert [said.turn for said in caller.report.lines] == [1]
    assert caller.heard[0] == ("receptionist", BROKE_UP_HELP)  # not the greeting never heard
    assert line.written[1] <= line.played[1]
    assert not caller.report.gave_up


def test_a_caller_hangs_up_on_goodbye_with_lines_left(
    business: Business, db_path: Path, clock: FixedClock
) -> None:
    voice = FakeSpeaker(encoding="linear16", sample_rate=BROWSER.sample_rate)
    llm = ScriptedLLM.of([ScriptedReply("We're full on Thursday. Thanks for calling, goodbye.")])
    session, listener, line, caller = live_call(business, db_path, clock, voice, llm)

    async def go() -> None:
        call = asyncio.create_task(session.run())
        talking = asyncio.create_task(caller.run())
        await line.until(lambda: bool(caller.report.lines) or talking.done(), 5.0)
        first = caller.report.lines[0].text
        listener.say(Words(first, final=True), CallerFinished(first, 0.5, "speech_final"))
        await asyncio.wait_for(talking, 5.0)
        await asyncio.wait_for(call, 5.0)

    asyncio.run(go())
    assert [said.turn for said in caller.report.lines] == [1]  # four lines in the script
    assert caller.report.hung_up and session.ended_by == "caller hung up"


def test_a_line_started_on_words_that_then_broke_up_is_thought_again(business: Business) -> None:
    caller, session, brain = slow_caller(business, 0.01)
    said = SaidLine(turn=1, at_bytes=0, size=640, speech_ends=None)
    said.replies_before = 1

    async def go() -> OwnLine:
        line = caller.line
        await line.send_event({"type": "turn", "text": "A basic service, please."})
        await line.send_event({"type": "agent", "reply": 2, "text": "Nine or ten on Thursday?"})
        await line.send_event({"type": "written", "reply": 2})

        async def breaks_up() -> None:
            await asyncio.sleep(0.05)
            fallback = {"type": "agent", "reply": 2, "text": BROKE_UP_AGAIN}
            await line.send_event({**fallback, "broke_up": True, "heard": ""})
            await line.send_audio(bytes(BROWSER.bytes_per_second))
            await line.send_mark("2.end")

        breaking = asyncio.create_task(breaks_up())
        heard, own = await caller._hear_answer(said, "Yes please.", think=True)
        await breaking
        assert heard and own is not None
        await own.task
        return own

    own = asyncio.run(go())
    assert own.heard == BROKE_UP_AGAIN and len(brain.asked_at) == 2
    assert caller.heard == [("receptionist", BROKE_UP_AGAIN)]
