"""A scripted caller on a live line, for the voice runs: the caller's recorded lines go down the
line in real time, and the far end plays the receptionist's audio back in real time.

`Line` is the caller's end, as the demo page behaves (session.py's `Transport`): reply audio plays
at the speed it would be heard, each mark comes back when playback reaches it, and `clear` drops
what hasn't played and sends the waiting marks back at once. It notes when each reply's first
audio arrived and when each reply finished playing.

`VoiceCaller` is the person: their microphone sends a 20 ms frame every 20 ms for the whole call,
silence when they aren't talking, as a browser does. They wait for the greeting to end, pause, say
their line, and wait for the answer to finish before saying the next one. A turn with
`interrupt_after_words` is cut into: the next line starts once that many words of the reply have
played (at Aura's pace, about 2.5 words a second). A silent turn says nothing and waits for
whatever the receptionist says next. A moment after the last line's answer they hang up, unless
the receptionist has ended the call already (a hand-over, or goodbye after a silence).

When an answer asks something, the caller's model (caller_brain.py) may say a line of its own
first, from the script's facts: it is spoken by Aura's REST voice there and then, in the caller's
voice, and goes down the line like any other. The words of each reply come from the page events,
as the demo page shows them.

Two times come out for every line, both on the same clock: when the caller's last word went down
the line (where the line's speech ends, found in its audio) and when the next reply's first audio
came back. The difference is the caller's view of the wait, which includes the end-of-speech
silence the speech-to-text needs (plan, section 5i)."""

from __future__ import annotations

import asyncio
import contextlib
import time as timer
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from callbook.audio import AudioFormat, silence
from callbook.caller_brain import FollowUps
from callbook.scripts import CallScript
from callbook.session import CallSession
from callbook.speak import SpeakError
from callbook.spend import BudgetStop

# A line the caller's model added, spoken: its audio in the call's format, and where speech ends.
Synthesize = Callable[[str], Awaitable[tuple[bytes, float | None]]]

WORDS_PER_SECOND = 2.5  # how fast Aura speaks a reply, to know when a caller who cuts in does
ANSWER_PAUSE = 0.6  # seconds a caller takes to start answering once the receptionist stops
WAIT_LIMIT = 45.0  # seconds a caller waits for an answer before giving up and hanging up


class Line:
    """The caller's end of the line: playback in real time, marks back as they are reached."""

    def __init__(
        self,
        audio_format: AudioFormat,
        *,
        speed: float = 1.0,
        monotonic: Callable[[], float] = timer.perf_counter,
    ) -> None:
        self.format = audio_format
        self.speed = speed  # 1.0 plays in real time; tests play faster
        self.monotonic = monotonic
        self.session: CallSession | None = None
        self.events: list[dict[str, Any]] = []
        self.first_audio: dict[int, float] = {}  # reply number: when its first audio came
        self.played: dict[int, float] = {}  # reply number: when it finished playing
        self.turn_replies: set[int] = set()  # replies to the caller's words, not fixed lines
        self.reply_text: dict[int, str] = {}  # reply number: its words, from the page events
        self.audio_bytes = 0
        self._reply = 0  # the reply now arriving, from the page events
        self._until = 0.0  # when what was sent will have played, on the event loop's clock
        self._waiting: list[tuple[str, float]] = []  # marks in order, and when each is reached
        self._timer: asyncio.TimerHandle | None = None
        self._changed = asyncio.Event()

    # ------------------------------------------------------------------ the transport

    async def send_audio(self, audio: bytes) -> None:
        if self._reply and self._reply not in self.first_audio:
            self.first_audio[self._reply] = self.monotonic()
            self._changed.set()
        self.audio_bytes += len(audio)
        now = asyncio.get_running_loop().time()
        self._until = max(self._until, now) + self.format.seconds(len(audio)) / self.speed

    async def send_mark(self, name: str) -> None:
        self._waiting.append((name, self._until))
        self._schedule()

    async def clear(self) -> None:
        self._until = 0.0
        self._cancel_timer()
        waiting, self._waiting = self._waiting, []
        for name, _ in waiting:
            self._return(name, played=False)

    async def send_event(self, event: dict[str, Any]) -> None:
        self.events.append(event)
        if event.get("type") == "turn" and self.session is not None:
            # The session starts the reply to the caller's words right after telling the page.
            self.turn_replies.add(self.session.replies + 1)
        elif event.get("type") == "resumed":
            # A reply carried on after a barge-in that led nowhere: it answers the caller too.
            self.turn_replies.add(int(event["reply"]))
        elif event.get("type") == "agent":
            number = int(event.get("reply", 0))
            self._reply = max(self._reply, number)
            self.reply_text[number] = self.reply_text.get(number, "") + str(event.get("text", ""))

    # ------------------------------------------------------------------ waiting on it

    async def until(self, ready: Callable[[], bool], timeout: float) -> bool:
        """Wait until `ready()` is true, or the time runs out (False)."""
        deadline = self.monotonic() + timeout
        while not ready():
            left = deadline - self.monotonic()
            if left <= 0:
                return False
            self._changed.clear()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._changed.wait(), min(left, 0.25))
        return True

    def played_after(self, reply: int) -> int | None:
        """The first reply numbered above `reply` that has played to the end."""
        later = [n for n in self.played if n > reply]
        return min(later) if later else None

    def audio_after(self, reply: int, *, answers_only: bool = False) -> int | None:
        """The first reply numbered above `reply` whose audio has started. With `answers_only`,
        only a reply to the caller's words counts, not a fixed line such as a silence prompt."""
        later = [n for n in self.first_audio if n > reply]
        if answers_only:
            later = [n for n in later if n in self.turn_replies]
        return min(later) if later else None

    def poke(self) -> None:
        """Something a waiter may be waiting for has changed."""
        self._changed.set()

    def hang_up(self) -> None:
        """The call is over: marks still waiting go nowhere."""
        self.session = None
        self._cancel_timer()
        self._waiting = []
        self.poke()

    # ------------------------------------------------------------------ internals

    def _schedule(self) -> None:
        """One timer for the next mark, so marks come back in the order they were sent."""
        if self._timer is None and self._waiting:
            loop = asyncio.get_running_loop()
            self._timer = loop.call_at(self._waiting[0][1], self._reached)

    def _cancel_timer(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def _reached(self) -> None:
        self._timer = None
        now = asyncio.get_running_loop().time()
        while self._waiting and self._waiting[0][1] <= now + 1e-6:
            name, _ = self._waiting.pop(0)
            self._return(name, played=True)
        self._schedule()

    def _return(self, name: str, *, played: bool) -> None:
        number, _, piece = name.partition(".")
        if played and piece == "end" and number.isdigit():
            self.played.setdefault(int(number), self.monotonic())
            self._changed.set()
        if self.session is not None:
            asyncio.ensure_future(self.session.mark(name))


@dataclass
class SaidLine:
    turn: int | None  # the script's turn, from 1; None for a line the caller's model added
    at_bytes: int  # where in the caller's audio stream it starts
    size: int
    speech_ends: float | None  # seconds into the line's audio
    text: str = ""
    generated: bool = False
    audio: bytes = b""  # a generated line's audio, for the call's recording
    replies_before: int = 0  # the session's replies when the caller started the line
    finished_at: float | None = None  # when its last word went down the line
    answered_at: float | None = None  # when the next reply's first audio came back
    cut_in: bool = False  # said over the receptionist

    @property
    def wait_ms(self) -> float | None:
        if self.finished_at is None or self.answered_at is None:
            return None
        return round((self.answered_at - self.finished_at) * 1000, 1)


@dataclass
class CallerReport:
    lines: list[SaidLine] = field(default_factory=list)
    audio_bytes: int = 0
    gave_up: bool = False
    hung_up: bool = False
    problems: list[str] = field(default_factory=list)  # a line of their own that couldn't be said


class VoiceCaller:
    """Says a script's lines down a live line in real time (see the module's docstring)."""

    def __init__(
        self,
        script: CallScript,
        audio: dict[int, tuple[bytes, float | None]],
        line: Line,
        session: CallSession,
        *,
        on_frame: Callable[[float], None] | None = None,
        pause: float = ANSWER_PAUSE,
        wait_limit: float = WAIT_LIMIT,
        words_per_second: float = WORDS_PER_SECOND,
        speed: float = 1.0,
        follow: FollowUps | None = None,
        synthesize: Synthesize | None = None,
    ) -> None:
        self.script = script
        self.audio = audio  # turn: (audio in the call's format, where its speech ends)
        self.line = line
        self.session = session
        self.format = line.format
        self.on_frame = on_frame  # told each frame's seconds before it goes (the spend meter)
        self.pause = pause
        self.wait_limit = wait_limit
        self.words_per_second = words_per_second
        self.speed = speed  # 1.0 is real time; tests run faster
        self.follow = follow if synthesize is not None else None
        self.synthesize = synthesize
        self.heard: list[tuple[str, str]] = []  # the call as the caller had it, for their model
        self.report = CallerReport()
        self.ended = asyncio.Event()  # the harness sets it when the session has ended the call
        self.error: Exception | None = None  # what stopped the microphone (the spend cap)
        self._queue = bytearray()
        self._queued: list[SaidLine] = []
        self._sent = 0

    async def run(self) -> CallerReport:
        sending = asyncio.create_task(self._microphone())
        try:
            await self._converse()
        finally:
            sending.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await sending
            self.report.audio_bytes = self._sent
        return self.report

    # ------------------------------------------------------------------ the conversation

    async def _converse(self) -> None:
        if not await self._answer_after(0):  # the greeting
            return
        self._heard_reply(0)
        cut_in = False
        turns = self.script.turns
        for number, turn in enumerate(turns, start=1):
            if self.ended.is_set():
                return
            if not turn.caller.strip():
                before = self.session.replies
                if not await self._answer_after(before):
                    return
                self._heard_reply(before)
                continue
            if not cut_in:
                await self._sleep(self.pause)
            audio, ends = self.audio[number]
            said = self._say(number, turn.caller, audio, ends, cut_in=cut_in)
            if not await self._spoken(said):
                return
            following = turns[number] if number < len(turns) else None
            words = turn.interrupt_after_words
            cut_in = words is not None and following is not None and bool(following.caller.strip())
            if cut_in:
                assert words is not None
                if not await self._cut_into_answer(said, words):
                    return
                continue
            if not await self._answer_after(said.replies_before, said):
                return
            reply = self._heard_reply(said.replies_before)
            next_line = following.caller if following is not None else None
            silence_next = next_line is not None and not next_line.strip()
            if not silence_next and not await self._follow_up(reply, next_line):
                return
        # A moment after the last answer, as a person would; by then a receptionist who has put
        # the call through or said goodbye has ended it.
        await self._sleep(self.pause)
        if not self.ended.is_set() and not self.session.ended_by:
            self.report.hung_up = True
            self.session.hang_up()

    async def _follow_up(self, reply: str, next_line: str | None) -> bool:
        """Lines of the caller's own, while their model has something to say to the answer
        before the next fixed line. False if the call ended or the caller gave up."""
        if self.follow is None or self.synthesize is None:
            return True
        while not self.ended.is_set():
            try:
                extra = await self.follow.answer(self.heard, reply, next_line)
                if extra is None:
                    return True
                audio, ends = await self.synthesize(extra)
            except SpeakError as exc:
                self.report.problems.append(f"a line of the caller's own couldn't be said: {exc}")
                return True  # the fixed line, then
            except BudgetStop as exc:  # the spend cap: end the call, as the microphone does
                self.error = exc
                self.ended.set()
                self.session.hang_up()
                return False
            await self._sleep(self.pause)
            said = self._say(None, extra, audio, ends, cut_in=False)
            if not await self._spoken(said):
                return False
            if not await self._answer_after(said.replies_before, said):
                return False
            reply = self._heard_reply(said.replies_before)
        return False

    def _heard_reply(self, replies: int) -> str:
        """The words of the reply that answered, as the caller heard them."""
        number = self.line.played_after(replies)
        text = self.line.reply_text.get(number, "").strip() if number is not None else ""
        self.heard.append(("receptionist", text))
        return text

    async def _spoken(self, said: SaidLine) -> bool:
        """Wait until the line's last word has gone down the line."""
        return await self._wait(lambda: said.finished_at is not None)

    async def _cut_into_answer(self, said: SaidLine, words: int) -> bool:
        """Wait until `words` words of the answer have played, to talk over the rest."""
        before = said.replies_before
        if not await self._wait(lambda: self.line.audio_after(before) is not None):
            return False
        reply = self.line.audio_after(before)
        assert reply is not None
        answer = self.line.audio_after(before, answers_only=True)
        if answer is not None:
            said.answered_at = self.line.first_audio[answer]
        heard = words / self.words_per_second
        await self._sleep_until(self.line.first_audio[reply] + heard / self.speed)
        return True

    async def _answer_after(self, replies: int, said: SaidLine | None = None) -> bool:
        """Wait for a reply numbered above `replies` to finish playing. False if the call ended
        or the caller gave up. The line was answered by that reply if it was one to the
        caller's words (not a silence prompt); a reply cut off by the rest of the line, when
        the speech-to-text ended a turn at a pause inside it, never finishes playing, so it
        doesn't count."""
        ok = await self._wait(lambda: self.line.played_after(replies) is not None)
        reply = self.line.played_after(replies)
        if said is not None and reply is not None and reply in self.line.turn_replies:
            said.answered_at = self.line.first_audio.get(reply)
        return ok

    async def _wait(self, ready: Callable[[], object]) -> bool:
        def done() -> bool:
            return bool(ready()) or self.ended.is_set()

        # Not sped up in tests: how long the receptionist takes to answer is real time anyway.
        if not await self.line.until(done, self.wait_limit):
            self.report.gave_up = True
            self.session.hang_up()
            return False
        return not self.ended.is_set() or bool(ready())

    def _say(
        self, turn: int | None, text: str, audio: bytes, ends: float | None, *, cut_in: bool
    ) -> SaidLine:
        said = SaidLine(
            turn,
            self._sent + len(self._queue),
            len(audio),
            ends,
            text=text,
            generated=turn is None,
            audio=audio if turn is None else b"",
            cut_in=cut_in,
        )
        self.heard.append(("caller", text))
        # Replies from here on may answer this line; any before it can't.
        said.replies_before = self.session.replies
        self._queue.extend(audio)
        self._queued.append(said)
        self.report.lines.append(said)
        return said

    # ------------------------------------------------------------------ the microphone

    async def _microphone(self) -> None:
        try:
            await self._send_frames()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # the spend cap, or the listener gone: end the call
            self.error = exc
            self.ended.set()
            self.line.poke()
            self.session.hang_up()

    async def _send_frames(self) -> None:
        size = self.format.frame_bytes
        seconds = self.format.seconds(size)
        started = timer.perf_counter()
        sent_frames = 0
        quiet = silence(self.format, size)
        while True:
            if self._queue:
                frame = bytes(self._queue[:size])
                del self._queue[:size]
                frame += quiet[len(frame) :]
            else:
                frame = quiet
            if self.on_frame is not None:
                self.on_frame(seconds)
            await self.session.audio(frame)
            self._sent += len(frame)
            self._note_finished()
            sent_frames += 1
            wait = started + sent_frames * seconds / self.speed - timer.perf_counter()
            await asyncio.sleep(max(0.0, wait))

    def _note_finished(self) -> None:
        for said in self._queued:
            spoken = said.size
            if said.speech_ends is not None:
                spoken = min(said.size, self._bytes(said.speech_ends))
            if self._sent >= said.at_bytes + spoken:
                said.finished_at = self.line.monotonic()
                self.line.poke()
        self._queued = [s for s in self._queued if s.finished_at is None]

    def _bytes(self, seconds: float) -> int:
        return int(seconds * self.format.bytes_per_second)

    async def _sleep(self, seconds: float) -> None:
        await asyncio.sleep(seconds / self.speed)

    async def _sleep_until(self, at: float) -> None:
        wait = at - self.line.monotonic()
        if wait > 0:
            await asyncio.sleep(wait)
