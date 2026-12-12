from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

import pytest

from callbook.audio import BROWSER, PHONE
from callbook.brain import SILENT_GOODBYE, STILL_THERE, Conversation
from callbook.business import Business
from callbook.calls import CallLog, CallRecord
from callbook.clock import FixedClock
from callbook.listen import CallerFinished, ListenError, ScriptedCaller, SpeechStarted, Words
from callbook.llm import LLM, LLMEvent, ModelRequest, ScriptedLLM, ScriptedReply, ToolCall
from callbook.scripts import demo_script
from callbook.session import CallResult, CallSession, Piece, Reply
from callbook.speak import FakeSpeaker, SpeakError
from callbook.store import BookingStore
from tests.session_kit import Playback, QueueListener, until

SLOTS = ToolCall("find_slots", {"service": "basic-service", "date": "2026-12-10"})
BOOK = ToolCall(
    "book_appointment",
    {
        "service": "basic-service",
        "date": "2026-12-10",
        "time": "09:30",
        "name": "Ada Sprocket",
        "phone": "07700 900123",
        "surname_spelled": "S-P-R-O-C-K-E-T",
    },
)
TRANSFER = ToolCall("transfer_to_person", {"reason": "asked for a person", "summary": "x"})


class Call:
    """One call's parts, for a test to drive."""

    def __init__(
        self,
        db_path: Path,
        business: Business,
        clock: FixedClock,
        llm: LLM,
        *,
        listener: Any = None,
        speaker: Any = None,
        playback: Playback | None = None,
        **kw: Any,
    ) -> None:
        self.log = CallLog(db_path, clock)
        self.store = BookingStore(db_path, business, clock)
        self.conversation = Conversation(
            business=business,
            store=self.store,
            llm=llm,
            recorder=self.log.start("phone"),
            clock=clock,
        )
        self.listener = listener if listener is not None else QueueListener()
        self.speaker = speaker if speaker is not None else FakeSpeaker()
        self.playback = playback if playback is not None else Playback()
        self.session = CallSession(
            self.conversation, self.listener, self.speaker, self.playback, **kw
        )
        self.playback.session = self.session

    def start(self) -> asyncio.Task[CallResult]:
        return asyncio.create_task(self.session.run())

    def played(self, name: str) -> bool:
        return name in self.playback.returned

    def record(self) -> CallRecord:
        record = self.log.get(self.conversation.recorder.id)
        assert record is not None
        return record

    def stages(self) -> list[str]:
        return [e.data["name"] for e in self.record().events if e.kind == "stage"]


@pytest.fixture
def parts(
    db_path: Path, business: Business, clock: FixedClock
) -> tuple[Path, Business, FixedClock]:
    return db_path, business, clock


def turn(text: str) -> tuple[Words, CallerFinished]:
    return Words(text, final=True), CallerFinished(text, 1.5, "speech_final")


# ---------------------------------------------------------------------------- a whole call


def test_a_call_greets_listens_books_and_logs_every_stage(
    parts: tuple[Path, Business, FixedClock],
) -> None:
    llm = ScriptedLLM.of(
        [
            ScriptedReply(tool_calls=(SLOTS,)),
            ScriptedReply("I have nine, half past nine or ten. Which suits you?"),
            ScriptedReply(tool_calls=(BOOK,)),
            ScriptedReply("You're booked in for half past nine on Thursday."),
        ]
    )
    call = Call(*parts, llm)

    async def run() -> CallResult:
        task = call.start()
        await until(lambda: call.played("1.end"))  # the greeting
        call.listener.say(SpeechStarted(0.2), *turn("A basic service on Thursday?"))
        await until(lambda: call.played("2.end"))
        call.listener.say(*turn("Half nine. Ada Sprocket, S-P-R-O-C-K-E-T, 07700 900123."))
        await until(lambda: call.played("3.end"))
        call.listener.finish()  # the caller goes
        return await task

    result = asyncio.run(run())
    assert result.outcome == "booked" and result.ended_by == "caller finished"
    assert result.handover is None
    marks = [name for kind, name in call.playback.log if kind == "mark"]
    assert marks == ["1.0", "1.end", "2.0", "2.1", "2.end", "3.0", "3.end"]
    agent = call.playback.events("agent")
    assert agent[0]["text"].startswith("Thanks for calling Quillbrook Cycles.")
    assert [t["name"] for t in call.playback.events("tool")] == ["find_slots", "book_appointment"]
    assert call.playback.events("tool")[1]["result"]["reference"].startswith("QB-")
    assert [t["text"] for t in call.playback.events("turn")][0] == "A basic service on Thursday?"
    assert len(call.store.bookings()) == 1
    stages = call.stages()
    for stage in ("caller_finished", "first_text", "first_sentence", "first_audio"):
        assert stages.count(stage) == 2, stage
    assert stages.count("reply_played") == 2 and stages[-1] == "call_end"
    record = call.record()
    assert len(record.first_sound_latencies()) == 2 and record.outcome == "booked"
    finished = [e.data for e in record.events if e.data.get("name") == "caller_finished"]
    assert finished[0] == {
        "name": "caller_finished",
        "by": "speech_final",
        "last_word_end_ms": 1500.0,
    }
    assert call.listener.closed


def test_speech_starts_while_the_model_is_still_writing(
    parts: tuple[Path, Business, FixedClock],
) -> None:
    text = "Sure. A full service takes two and a half hours and costs ninety-five pounds."
    llm = ScriptedLLM.of([ScriptedReply(text)], words_per_delta=1, delay=0.02)
    call = Call(*parts, llm)

    async def run() -> None:
        task = call.start()
        await until(lambda: call.played("1.end"))
        call.listener.say(*turn("How long is a full service?"))
        await until(lambda: call.played("2.end"))
        call.listener.finish()
        await task

    asyncio.run(run())
    log = call.playback.log
    greeting_done = log.index(("mark", "1.end"))
    first_audio = next(i for i, (k, _) in enumerate(log) if k == "audio" and i > greeting_done)
    last_text = max(i for i, (k, e) in enumerate(log) if k == "event" and e["type"] == "agent")
    assert first_audio < last_text  # "Sure." was spoken before the rest was written
    marks = [name for kind, name in log if kind == "mark"]
    assert marks[2:] == ["2.0", "2.1", "2.end"]
    # The page is told when the reply's words are all written, before all its audio has gone.
    assert call.playback.events("written") == [
        {"type": "written", "reply": 1},
        {"type": "written", "reply": 2},
    ]
    written = log.index(("event", {"type": "written", "reply": 2}))
    assert last_text < written < log.index(("mark", "2.end"))


def test_sentences_already_waiting_are_spoken_together(
    parts: tuple[Path, Business, FixedClock],
) -> None:
    speaker = FakeSpeaker(realtime=0.05)  # a slow voice: the model is done before it is
    llm = ScriptedLLM.of([ScriptedReply("Yes. We open at nine. We close at six. See you then.")])
    call = Call(*parts, llm, speaker=speaker)

    async def run() -> None:
        task = call.start()
        await until(lambda: call.played("1.end"))
        call.listener.say(*turn("When are you open?"))
        await until(lambda: call.played("2.end"))
        call.listener.finish()
        await task

    asyncio.run(run())
    assert speaker.spoken[1:] == ["Yes.", "We open at nine. We close at six. See you then."]


# ---------------------------------------------------------------------------- barge-in


class SlowLLM:
    """A scripted model that writes slowly and notes being stopped halfway."""

    def __init__(self, replies: list[ScriptedReply], delay: float) -> None:
        self.inner = ScriptedLLM.of(replies, words_per_delta=1, delay=delay)
        self.model = "scripted"
        self.stopped_early = 0

    @property
    def requests(self) -> list[ModelRequest]:
        return self.inner.requests

    async def stream(self, request: ModelRequest) -> AsyncGenerator[LLMEvent, None]:
        finished = False
        try:
            async for event in self.inner.stream(request):
                yield event
            finished = True
        finally:
            if not finished:
                self.stopped_early += 1


def test_talking_over_a_reply_stops_the_model_the_voice_and_the_buffer(
    parts: tuple[Path, Business, FixedClock],
) -> None:
    long = "We have nine. Then half past nine, ten, half past ten, eleven and half past eleven."
    llm = SlowLLM([ScriptedReply(long), ScriptedReply("Friday works too.")], delay=0.03)
    call = Call(*parts, llm, playback=Playback(speed=0.1))

    async def run() -> None:
        task = call.start()
        await until(lambda: call.played("1.end"))
        call.listener.say(*turn("Basic service Thursday?"))
        await until(lambda: call.played("2.0"))  # "We have nine." was heard
        call.listener.say(Words("Actually", final=False))
        await until(lambda: ("clear", None) in call.playback.log)
        call.listener.say(*turn("Actually, Friday?"))
        await until(lambda: call.played("3.end"))
        call.listener.finish()
        await task

    asyncio.run(run())
    assert llm.stopped_early == 1
    log = call.playback.log
    cleared = log.index(("clear", None))
    # Nothing of reply 2 is sent after the clear: every mark after it belongs to reply 3.
    assert [n for k, n in log[cleared:] if k == "mark"] == ["3.0", "3.end"]
    # The model heard what the caller heard, as the start of its own reply.
    heard = llm.requests[1].messages[-2]
    assert heard["role"] == "assistant" and str(heard["content"]).startswith("We have nine.")
    assert llm.requests[1].messages[-1] == {"role": "user", "content": "Actually, Friday?"}
    barge = call.playback.events("barge_in")
    assert len(barge) == 1 and barge[0]["heard"].startswith("We have nine.")
    assert "barge_in" in call.stages() and call.record().barge_ins() == 1
    assert call.stages().count("reply_played") == 1  # reply 3's; reply 2 was never finished


def test_one_unsure_interim_word_doesnt_stop_the_reply_but_a_sure_one_does(
    parts: tuple[Path, Business, FixedClock],
) -> None:
    long = "We have nine. Then half past nine, ten, half past ten, eleven and half past eleven."
    llm = ScriptedLLM.of(
        [ScriptedReply(long), ScriptedReply("You're welcome."), ScriptedReply("Friday, yes.")]
    )
    call = Call(*parts, llm, playback=Playback(speed=0.1))

    async def run() -> None:
        task = call.start()
        await until(lambda: call.played("1.end"))
        call.listener.say(*turn("Basic service Thursday?"))
        await until(lambda: call.played("2.0"))
        call.listener.say(Words("Zero", final=False, confidence=0.42))  # noise on the line
        await until(lambda: call.played("2.end"))
        call.listener.say(*turn("Thanks."))
        await until(lambda: ("mark", "3.0") in call.playback.log)
        call.listener.say(Words("Sorry", final=False, confidence=0.93))  # the caller cuts in
        await until(lambda: ("clear", None) in call.playback.log)
        call.listener.say(*turn("Sorry, Friday?"))
        await until(lambda: call.played("4.end"))
        call.listener.finish()
        await task

    asyncio.run(run())
    stray = [e.data for e in call.record().events if e.data.get("name") == "stray_word"]
    assert stray == [{"name": "stray_word", "text": "Zero", "confidence": 0.42}]
    assert call.record().barge_ins() == 1  # only the sure word stopped a reply
    assert not call.conversation.failed and len(llm.requests) == 3


def test_talking_over_a_finished_reply_still_playing_adds_a_note(
    parts: tuple[Path, Business, FixedClock],
) -> None:
    llm = ScriptedLLM.of(
        [ScriptedReply("We have nine, half past nine or ten on Thursday."), ScriptedReply("Ten.")]
    )
    playback = Playback()
    call = Call(*parts, llm, playback=playback)

    async def run() -> None:
        task = call.start()
        await until(lambda: call.played("1.end"))
        playback.hold_marks = True  # the reply is sent in full but still playing
        call.listener.say(*turn("Basic service Thursday?"))
        await until(lambda: ("mark", "2.end") in playback.log)
        call.listener.say(*turn("Ten, please."))
        await until(lambda: ("mark", "3.end") in playback.log)
        playback.release_marks()
        call.listener.finish()
        await task

    asyncio.run(run())
    assert ("clear", None) in playback.log
    # The clear sent back reply 2's held marks, as Twilio does; they finished nothing.
    cleared = playback.log.index(("clear", None))
    assert playback.returned[:3] == ["1.0", "1.end", "2.0"]
    assert "2.end" in playback.returned and cleared > 0
    assert [e.data.get("name") for e in call.record().events].count("reply_played") == 1
    note = llm.requests[1].messages[-1]
    assert note["role"] == "system" and "interrupted your last reply" in str(note["content"])


def test_words_said_before_the_reply_even_started_are_kept(
    parts: tuple[Path, Business, FixedClock],
) -> None:
    llm = ScriptedLLM.of([ScriptedReply("Friday it is.")])
    call = Call(*parts, llm)

    async def run() -> None:
        task = call.start()
        await until(lambda: call.played("1.end"))
        call.listener.say(
            *turn("Basic service Thursday?"), Words("Or", final=False), *turn("Or Friday.")
        )
        await until(lambda: call.played("3.end"))
        call.listener.finish()
        await task

    asyncio.run(run())
    assert len(llm.requests) == 1
    assert llm.requests[0].messages[-1] == {
        "role": "user",
        "content": "Basic service Thursday? Or Friday.",
    }


# -------------------------------------------------------------- a barge-in that leads nowhere


def test_a_reply_stopped_while_being_written_is_asked_for_again_if_no_turn_follows(
    parts: tuple[Path, Business, FixedClock],
) -> None:
    long = "We have nine. Then half past nine, ten, half past ten, eleven and half past eleven."
    llm = SlowLLM([ScriptedReply(long), ScriptedReply("Nine, or half past nine.")], delay=0.03)
    call = Call(*parts, llm, quiet_seconds=0.1, silence_seconds=60)

    async def run() -> None:
        task = call.start()
        await until(lambda: call.played("1.end"))
        call.listener.say(*turn("Basic service Thursday?"))
        await until(lambda: len(llm.requests) == 1 and len(call.playback.events("agent")) > 1)
        call.listener.say(Words("Hmm", final=False))  # then nothing: the speech-to-text drops it
        await until(lambda: call.played("3.end"))
        call.listener.finish()
        await task

    asyncio.run(run())
    assert llm.stopped_early == 1 and len(llm.requests) == 2
    resumed = llm.requests[1].messages
    assert resumed[-2] == {"role": "user", "content": "Basic service Thursday?"}
    assert resumed[-1]["role"] == "system" and "Noise on the line" in str(resumed[-1]["content"])
    assert call.conversation.messages[-1]["role"] == "assistant"
    stages = call.stages()
    assert stages.count("barge_in") == 1 and "carry_on" in stages and "resume" in stages
    assert {"type": "resumed", "reply": 3} in call.playback.events("resumed")


def test_a_reply_written_in_full_is_said_again_from_the_piece_that_was_playing(
    parts: tuple[Path, Business, FixedClock],
) -> None:
    llm = ScriptedLLM.of(
        [ScriptedReply("We have nine. Or half past nine, ten, or eleven on Thursday.")]
    )
    speaker = FakeSpeaker(realtime=0.2)  # five times real time
    call = Call(*parts, llm, speaker=speaker, quiet_seconds=0.1, silence_seconds=60)

    async def run() -> None:
        task = call.start()
        await until(lambda: call.played("1.end"))
        call.listener.say(*turn("Basic service Thursday?"))
        await until(lambda: call.played("2.0"))  # "We have nine." was heard
        call.listener.say(SpeechStarted(4.0), Words("Uh", final=False))
        await until(lambda: call.played("3.end"))
        call.listener.finish()
        await task

    asyncio.run(run())
    assert len(llm.requests) == 1  # said again with no new model call
    assert speaker.spoken[-1] == "Or half past nine, ten, or eleven on Thursday."
    again = [e for e in call.playback.events("agent") if e["reply"] == 3]
    assert again == [
        {"type": "agent", "reply": 3, "text": "Or half past nine, ten, or eleven on Thursday."}
    ]
    assert call.stages().count("reply_played") == 1  # reply 3's: reply 2 never finished


def test_a_fixed_line_stopped_by_a_sound_is_said_again(
    parts: tuple[Path, Business, FixedClock],
) -> None:
    speaker = FakeSpeaker(realtime=0.2)
    call = Call(*parts, ScriptedLLM.of([]), speaker=speaker, quiet_seconds=0.1)

    async def run() -> None:
        task = call.start()
        await until(lambda: speaker.spoken != [])  # the greeting is being spoken
        call.listener.say(Words("Oh", final=False))
        await until(lambda: call.played("2.end"))
        call.session.hang_up()
        await task

    asyncio.run(run())
    greeting = call.conversation.business.greeting
    assert [e["text"] for e in call.playback.events("agent")] == [greeting, greeting]
    agent = [e.data for e in call.record().events if e.kind == "agent"]
    assert agent[1].get("interrupted") is True and agent[2] == {"text": greeting}


def test_a_sound_with_no_turn_after_it_starts_the_silence_timer_again(
    parts: tuple[Path, Business, FixedClock],
) -> None:
    call = Call(*parts, ScriptedLLM.of([]), silence_seconds=0.3, quiet_seconds=0.05)

    async def run() -> CallResult:
        task = call.start()
        await until(lambda: call.played("1.end"))
        call.listener.say(SpeechStarted(1.0))  # a breath, or the line; it stops the timer
        return await task

    result = asyncio.run(run())
    assert result.ended_by == "silence"
    assert [e["text"] for e in call.playback.events("agent")][1:] == [STILL_THERE, SILENT_GOODBYE]


def test_interrupting_the_greeting_is_logged_and_the_call_goes_on(
    parts: tuple[Path, Business, FixedClock],
) -> None:
    llm = ScriptedLLM.of([ScriptedReply("Yes, we're open until six.")])
    call = Call(*parts, llm, playback=Playback(speed=0.5))

    async def run() -> CallResult:
        task = call.start()
        await until(lambda: ("mark", "1.end") in call.playback.log)
        call.listener.say(*turn("Are you open today?"))
        await until(lambda: call.played("2.end"))
        call.listener.finish()
        return await task

    result = asyncio.run(run())
    assert result.outcome == "answered"
    agent = [e.data for e in call.record().events if e.kind == "agent"]
    assert agent[1].get("interrupted") is True  # the greeting, cut short
    assert llm.requests[0].messages == [{"role": "user", "content": "Are you open today?"}]


# ---------------------------------------------------------------------------- how calls end


def test_a_hand_over_ends_the_call_once_the_line_is_heard(
    parts: tuple[Path, Business, FixedClock],
) -> None:
    llm = ScriptedLLM.of(
        [ScriptedReply(tool_calls=(TRANSFER,)), ScriptedReply("Putting you through.")]
    )
    call = Call(*parts, llm)

    async def run() -> CallResult:
        task = call.start()
        await until(lambda: call.played("1.end"))
        call.listener.say(*turn("Can I talk to a person?"))
        return await task

    result = asyncio.run(run())
    assert result.ended_by == "handover" and result.outcome == "handover"
    assert result.handover is not None and result.handover.phone == "01632 960141"
    [handover] = call.playback.events("handover")
    assert handover["to"] == "the workshop desk" and handover["reason"] == "asked for a person"
    assert call.played("2.end")  # "Putting you through." was played first


def test_a_silent_caller_is_asked_once_then_the_call_ends(
    parts: tuple[Path, Business, FixedClock],
) -> None:
    llm = ScriptedLLM.of([])
    call = Call(*parts, llm, silence_seconds=0.05)
    result = asyncio.run(call.session.run())
    assert result.ended_by == "silence" and result.outcome == "silence"
    agent = [e["text"] for e in call.playback.events("agent")]
    assert agent[1:] == [STILL_THERE, SILENT_GOODBYE]
    assert llm.requests == []


def test_hanging_up_mid_reply_stops_it_and_logs_what_was_heard(
    parts: tuple[Path, Business, FixedClock],
) -> None:
    llm = SlowLLM([ScriptedReply("We have nine, half past nine, ten and eleven.")], delay=0.05)
    call = Call(*parts, llm)

    async def run() -> CallResult:
        task = call.start()
        await until(lambda: call.played("1.end"))
        call.listener.say(*turn("Basic service Thursday?"))
        await until(lambda: len(call.playback.events("agent")) > 2)
        call.session.hang_up()
        return await task

    result = asyncio.run(run())
    assert result.ended_by == "caller hung up" and llm.stopped_early == 1
    agent = [e.data for e in call.record().events if e.kind == "agent"]
    assert agent[-1].get("interrupted") is True
    assert call.listener.closed


def test_a_call_that_runs_too_long_is_ended(parts: tuple[Path, Business, FixedClock]) -> None:
    call = Call(*parts, ScriptedLLM.of([]), silence_seconds=0, max_seconds=0.1)
    result = asyncio.run(call.session.run())
    assert result.ended_by == "time limit" and "time_limit" in call.stages()


def test_a_speech_to_text_failure_ends_the_call_and_says_why(
    parts: tuple[Path, Business, FixedClock],
) -> None:
    call = Call(*parts, ScriptedLLM.of([]))

    async def run() -> CallResult:
        task = call.start()
        call.listener.fail(ListenError("Deepgram closed the stream: 1011 NET-0001"))
        return await task

    result = asyncio.run(run())
    assert result.ended_by == "speech-to-text failed"
    errors = [e.data["message"] for e in call.record().events if e.kind == "error"]
    assert errors == ["speech-to-text: Deepgram closed the stream: 1011 NET-0001"]


def test_a_voice_that_wont_speak_at_all_ends_the_call_and_says_why(
    parts: tuple[Path, Business, FixedClock],
) -> None:
    class BrokenVoice:
        tries = 0

        async def speak(self, text: str) -> AsyncGenerator[bytes, None]:
            self.tries += 1
            raise SpeakError("couldn't reach Aura: HTTP 401")
            yield b""  # pragma: no cover

    voice = BrokenVoice()
    call = Call(*parts, ScriptedLLM.of([]), speaker=voice)
    result = asyncio.run(call.session.run())
    assert result.ended_by == "speech failed"
    assert voice.tries == 3  # the greeting twice, then the line saying it broke up
    errors = [e.data["message"] for e in call.record().events if e.kind == "error"]
    assert errors == [
        "text-to-speech, tried twice: couldn't reach Aura: HTTP 401",
        "text-to-speech, saying the line broke up: couldn't reach Aura: HTTP 401",
    ]
    assert call.playback.events("error") == [
        {"type": "error", "message": "couldn't reach Aura: HTTP 401"}
    ]


class StallingVoice:
    """The fake voice, except that on the tries listed it goes quiet for good after
    `after_frames` frames, as a stalled connection does. It counts resets."""

    def __init__(self, stall: set[int], *, after_frames: int = 0) -> None:
        self.inner = FakeSpeaker()
        self.stall = stall
        self.after_frames = after_frames
        self.tries = 0
        self.resets = 0

    async def speak(self, text: str) -> AsyncGenerator[bytes, None]:
        self.tries += 1
        stalls = self.tries in self.stall
        frames = 0
        async for chunk in self.inner.speak(text):
            if stalls and frames == self.after_frames:
                await asyncio.sleep(3600)
            frames += 1
            yield chunk

    async def reset(self) -> None:
        self.resets += 1


def test_a_piece_with_no_audio_in_time_is_tried_again_on_a_new_connection(
    parts: tuple[Path, Business, FixedClock],
) -> None:
    voice = StallingVoice({1})
    call = Call(*parts, ScriptedLLM.of([]), speaker=voice, speech_seconds=0.05)

    async def run() -> None:
        task = call.start()
        await until(lambda: call.played("1.end"))
        call.session.hang_up()
        await task

    asyncio.run(run())
    assert voice.tries == 2 and voice.resets == 1
    retry = [e.data for e in call.record().events if e.data.get("name") == "speech_retry"]
    assert retry == [
        {"name": "speech_retry", "reply": 1, "piece": 0, "why": "no audio for 0.05 seconds"}
    ]
    assert not [e for e in call.record().events if e.kind == "error"]


def test_a_piece_that_starts_then_stalls_is_tried_again(
    parts: tuple[Path, Business, FixedClock],
) -> None:
    voice = StallingVoice({2}, after_frames=1)
    llm = ScriptedLLM.of([ScriptedReply("Yes.")])
    call = Call(*parts, llm, speaker=voice, speech_seconds=0.05)

    async def run() -> None:
        task = call.start()
        await until(lambda: call.played("1.end"))
        call.listener.say(*turn("Are you open?"))
        await until(lambda: call.played("2.end"))
        call.listener.finish()
        await task

    asyncio.run(run())
    assert voice.tries == 3  # the greeting, then "Yes." twice
    [retry] = [e.data for e in call.record().events if e.data.get("name") == "speech_retry"]
    assert retry["why"] == "no more audio for 0.05 seconds"


class TricklingVoice:
    """The fake voice, except that on the tries listed each frame comes `gap` seconds after the
    one before, slower than it plays, as on a slow connection."""

    def __init__(self, slow: set[int], gap: float) -> None:
        self.inner = FakeSpeaker()
        self.slow = slow
        self.gap = gap
        self.tries = 0

    async def speak(self, text: str) -> AsyncGenerator[bytes, None]:
        self.tries += 1
        slow = self.tries in self.slow
        async for chunk in self.inner.speak(text):
            if slow:
                await asyncio.sleep(self.gap)
            yield chunk


def test_audio_that_comes_slowly_but_keeps_coming_plays_on_and_isnt_said_twice(
    parts: tuple[Path, Business, FixedClock],
) -> None:
    # 12 December: on a slow connection a reply's audio took over 31 s to come, a limit on the
    # whole piece stopped it while it was still coming, and the retry said all of it again.
    # "Yes." is 13 frames, a little over a second at 80 ms a frame: longer than the old limit
    # for the whole piece (0.25 s and twice its length at 14 characters a second, 0.82 s), but
    # never 0.25 s without audio.
    voice = TricklingVoice({2}, gap=0.08)
    llm = ScriptedLLM.of([ScriptedReply("Yes.")])
    call = Call(*parts, llm, speaker=voice, speech_seconds=0.25)

    async def run() -> None:
        task = call.start()
        await until(lambda: call.played("1.end"))
        call.listener.say(*turn("Are you open?"))
        await until(lambda: call.played("2.end"), timeout=5.0)
        call.listener.finish()
        await task

    asyncio.run(run())
    assert voice.tries == 2  # the greeting, then "Yes." once
    assert "speech_retry" not in call.stages()
    assert not [e for e in call.record().events if e.kind == "error"]


def test_a_piece_that_fails_twice_says_the_line_broke_up_and_the_call_goes_on(
    parts: tuple[Path, Business, FixedClock],
) -> None:
    class FailsOnNine:
        def __init__(self) -> None:
            self.inner = FakeSpeaker()

        async def speak(self, text: str) -> AsyncGenerator[bytes, None]:
            if "nine" in text:
                raise SpeakError("Aura closed the connection: 1011")
            async for chunk in self.inner.speak(text):
                yield chunk

    llm = ScriptedLLM.of(
        [ScriptedReply("Sure. We have nine or ten on Thursday."), ScriptedReply("Ten it is.")]
    )
    call = Call(*parts, llm, speaker=FailsOnNine())

    async def run() -> CallResult:
        task = call.start()
        await until(lambda: call.played("1.end"))
        call.listener.say(*turn("Basic service Thursday?"))
        await until(lambda: call.played("2.end"))
        call.listener.say(*turn("Ten, please."))
        await until(lambda: call.played("3.end"))
        call.listener.finish()
        return await task

    result = asyncio.run(run())
    assert result.ended_by == "caller finished"
    # What the model hears: the piece that was spoken, then the line saying it broke up.
    assert llm.requests[1].messages[-2] == {"role": "user", "content": "Ten, please."}
    assert llm.requests[1].messages[-1] == {
        "role": "system",
        "content": 'The line broke up during your last reply. The caller heard only: "Sure.", '
        'and then you said: "Sorry, the line broke up for a moment. Could you say that again?"',
    }
    errors = [e.data["message"] for e in call.record().events if e.kind == "error"]
    assert errors == ["text-to-speech, tried twice: Aura closed the connection: 1011"]
    assert "speech_fallback" in call.stages()
    texts = [e["text"] for e in call.playback.events("agent") if e["reply"] == 2]
    assert texts[-1] == "Sorry, the line broke up for a moment. Could you say that again?"
    # The page is told what of the reply was heard, so it can show that, then the line.
    [fallback] = [e for e in call.playback.events("agent") if e.get("broke_up")]
    assert fallback["reply"] == 2 and fallback["heard"] == "Sure."


def test_billed_speech_is_logged_with_the_call(parts: tuple[Path, Business, FixedClock]) -> None:
    call = Call(
        *parts,
        ScriptedLLM.of([]),
        silence_seconds=0,
        stt_model="nova-3",
        tts_voice="aura-2-thalia-en",
    )

    async def run() -> None:
        task = call.start()
        for _ in range(50):  # one second of phone audio
            await call.session.audio(bytes(160))
        await until(lambda: call.played("1.end"))
        call.listener.finish()
        await task

    asyncio.run(run())
    totals = call.record().totals
    assert totals.stt_seconds == 1.0
    assert totals.tts_characters == len(call.conversation.business.greeting)
    assert totals.speech_cost is not None and totals.speech_cost > 0
    assert bytes(call.listener.audio) == bytes(8000)
    assert "audio_start" in call.stages()


# ---------------------------------------------------------------------------- the --fake demo


def test_the_scripted_caller_and_fake_voice_play_the_demo_to_a_booking(
    db_path: Path, business: Business
) -> None:
    script = demo_script(business)
    clock = FixedClock(script.now)
    caller = ScriptedCaller([t.caller for t in script.turns], pause=0, words_per_second=1000)
    call = Call(
        db_path,
        business,
        clock,
        script.fake_llm(),
        listener=caller,
        speaker=FakeSpeaker(encoding="linear16", sample_rate=16000),
        playback=Playback(BROWSER),
    )
    result = asyncio.run(call.session.run())
    assert result.outcome == "booked" and result.ended_by == "caller finished"
    [booking] = call.store.bookings()
    assert (booking.name, f"{booking.start:%H:%M}") == ("Ada Sprocket", "09:30")
    assert len(call.playback.audio) % 2 == 0 and len(call.playback.audio) > 0


# ---------------------------------------------------------------------------- what was heard


def test_what_was_heard_is_whole_pieces_and_a_share_of_the_one_playing() -> None:
    reply = Reply(1, "x", pieces=[Piece("We have nine.", 1.0), Piece("Or ten, or eleven.", 2.0)])
    reply.playing_since = 10.0
    assert reply.heard(10.0) == ""
    assert reply.heard(10.5) == "We"
    reply.played, reply.playing_since = 1, 11.0
    assert reply.heard(11.0) == "We have nine."
    assert reply.heard(12.0) == "We have nine. Or ten,"
    assert reply.heard(99.0) == "We have nine. Or ten, or eleven."


def test_phone_frames_are_20ms(parts: tuple[Path, Business, FixedClock]) -> None:
    call = Call(*parts, ScriptedLLM.of([]), silence_seconds=0)

    async def run() -> None:
        task = call.start()
        await until(lambda: call.played("1.end"))
        call.listener.finish()
        await task

    asyncio.run(run())
    sizes = [n for k, n in call.playback.log if k == "audio"]
    assert set(sizes[:-1]) == {PHONE.frame_bytes}
