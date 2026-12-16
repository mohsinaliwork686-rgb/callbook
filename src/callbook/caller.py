"""A scripted caller on a live line, for the voice runs: the caller's recorded lines go down the
line in real time, and the far end plays the receptionist's audio back in real time.

`Line` is the caller's end, as the demo page behaves (session.py's `Transport`): reply audio plays
at the speed it would be heard, each mark comes back when playback reaches it, and `clear` drops
what hasn't played and sends the waiting marks back at once. It notes when each reply's first audio
arrived and when each reply finished playing, and which replies had audio that came in slower than
it plays (`slow`), the network's doing, not the receptionist's. A reply whose end mark doesn't come
counts as finished once it has gone quiet: its words all written, the audio that came all played,
and nothing more for `QUIET_GAP`, as a person on a bad line would take it. And the caller gives up
only after `WAIT_LIMIT` with no audio at all. On the third live voice run of 12 December, on a slow
connection, three calls ended with the caller giving up `WAIT_LIMIT` after the read-back's words
were written, while its audio still came at about a third of the speed it plays (in one, from a
second try at the sentence after the first connection ended), its question unanswered.

`VoiceCaller` is the person: their microphone sends a 20 ms frame every 20 ms for the whole call,
silence when they aren't talking, as a browser does. They wait for the greeting to end, pause, say
their line, and wait for the answer to finish before saying the next one. A turn with
`interrupt_after_words` is cut into: the next line starts once that many words of the reply have
played (at Aura's pace, about 2.5 words a second). A silent turn says nothing and waits for
whatever the receptionist says next. A moment after the last line's answer they hang up, unless
the receptionist has ended the call already (a hand-over, or goodbye after a silence). A caller
who is a person (one with facts) hangs up as soon as the receptionist says goodbye, with any lines
left unsaid.

When an answer asks something, the caller's model (caller_brain.py) may say a line of its own
first, from the script's facts: it is spoken by Aura's REST voice there and then, in the caller's
voice, and goes down the line like any other. The words of each reply come from the page events, as
the demo page shows them. The caller starts on their line as soon as the answer's words are all
written (the page is told), while the answer is still being spoken, as a person thinks while they
listen; if it isn't ready within `OWN_LINE_SECONDS` of the answer ending, the fixed line goes
instead and the report says so, and the line, never said, doesn't count against the model's limit.
With no fixed line left, the caller waits for their own line for as long as the call is up, as a
person asked a question would, rather than hang up on it, and a line Aura couldn't say is asked for
once more. On the first live voice run of 12 December the model and Aura, asked only once the
answer had played, took 2 to 13 seconds a line on a slow connection, and once 24. On the second,
the caller started once the answer's audio had all come, but on a slow connection that was often
under a second before it finished playing, though its words had been written 10 to 25 seconds
before: three calls ended with the caller hanging up on a question while its line was still being
made.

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
from functools import partial
from typing import Any

from callbook.audio import AudioFormat, silence
from callbook.caller_brain import FollowUps, Said, hangs_up
from callbook.scripts import CallScript
from callbook.session import CallSession
from callbook.speak import SpeakError
from callbook.spend import BudgetStop
from callbook.voices import word_after_spelling

# A line the caller's model added, spoken: its audio in the call's format, and where speech ends.
Synthesize = Callable[[str], Awaitable[tuple[bytes, float | None]]]

WORDS_PER_SECOND = 2.5  # how fast Aura speaks a reply, to know when a caller who cuts in does
ANSWER_PAUSE = 0.6  # seconds a caller takes to start answering once the receptionist stops
WAIT_LIMIT = 45.0  # seconds with no sound from the receptionist before a caller hangs up
# Seconds of quiet after a reply's audio, all of it played, once its words are all written, for a
# reply whose end mark hasn't come to count as finished: under the session's 5 s with no audio
# before it tries a piece of speech again (session.py), so the caller answers what they heard
# rather than hear it again, and well over the wait for a piece's first audio, under 0.45 s in
# 36 of the 37 replies of 12 December's third run, on a slow connection (the other was a retry).
QUIET_GAP = 3.0
# Seconds after an answer ends that a line of the caller's own may still take to be ready while a
# fixed line is waiting. Inside the receptionist's 8 s silence prompt: on 12 December the caller's
# first words reached the speech-to-text and came back as a sound 0.6 s after they started at the
# median and 1.4 s at the 90th percentile.
OWN_LINE_SECONDS = 6.5


class Line:
    """The caller's end of the line: playback in real time, marks back as they are reached."""

    def __init__(
        self,
        audio_format: AudioFormat,
        *,
        speed: float = 1.0,
        quiet_gap: float = QUIET_GAP,
        monotonic: Callable[[], float] = timer.perf_counter,
    ) -> None:
        self.format = audio_format
        self.speed = speed  # 1.0 plays in real time; tests play faster
        self.quiet_gap = quiet_gap  # heard at the line's speed, as the audio is
        self.monotonic = monotonic
        self.session: CallSession | None = None
        self.events: list[dict[str, Any]] = []
        self.first_audio: dict[int, float] = {}  # reply number: when its first audio came
        # Reply number: when it finished playing, or the audio that came of it did, for one that
        # went quiet (`gone_quiet`).
        self.played: dict[int, float] = {}
        self.gone_quiet: dict[int, float] = {}  # replies finished with no end mark, and when
        self.slow: set[int] = set()  # replies with a piece whose audio came slower than it plays
        self.sent: dict[int, float] = {}  # reply number: when all of it had gone down the line
        self.written: dict[int, float] = {}  # reply number: when its words were all written
        self.turn_replies: set[int] = set()  # replies to the caller's words, not fixed lines
        self.reply_text: dict[int, str] = {}  # reply number: its words, from the page events
        self.audio_bytes = 0
        self.last_audio: float | None = None  # when the receptionist's audio last came
        self._reply = 0  # the reply now arriving, from the page events
        self._until = 0.0  # when what was sent will have played, on the event loop's clock
        self._waiting: list[tuple[str, float]] = []  # marks in order, and when each is reached
        self._timer: asyncio.TimerHandle | None = None
        self._written_at: dict[int, float] = {}  # as `written`, on the event loop's clock
        self._cut: set[int] = set()  # replies a clear stopped
        self._quiet: asyncio.TimerHandle | None = None
        self._piece: Arriving | None = None  # the piece of speech now arriving
        self._changed = asyncio.Event()

    # ------------------------------------------------------------------ the transport

    async def send_audio(self, audio: bytes) -> None:
        self.last_audio = self.monotonic()
        if self._reply and self._reply not in self.first_audio:
            self.first_audio[self._reply] = self.last_audio
            self._changed.set()
        self.audio_bytes += len(audio)
        seconds = self.format.seconds(len(audio))
        if self._piece is None or self._piece.reply != self._reply:
            self._piece = Arriving(self._reply, self.last_audio)
        self._piece.came(self.last_audio, seconds)
        now = asyncio.get_running_loop().time()
        self._until = max(self._until, now) + seconds / self.speed
        self._watch_quiet()

    async def send_mark(self, name: str) -> None:
        number, _, piece = name.partition(".")
        if piece == "end" and number.isdigit():
            self.sent.setdefault(int(number), self.monotonic())  # its words are all known now
            self._changed.set()
        self._end_piece()  # a mark follows each piece's audio
        self._waiting.append((name, self._until))
        self._schedule()

    async def clear(self) -> None:
        self._until = 0.0
        self._cancel_timer()
        self._cut.add(self._reply)
        self._end_piece()
        self._watch_quiet()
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
        elif event.get("type") == "written":
            self.written.setdefault(int(event["reply"]), self.monotonic())
            self._written_at.setdefault(int(event["reply"]), asyncio.get_running_loop().time())
            self._changed.set()
            self._watch_quiet()
        elif event.get("type") == "agent":
            number = int(event.get("reply", 0))
            self._reply = max(self._reply, number)
            text = str(event.get("text", ""))
            if event.get("broke_up"):
                # The line broke up: what was heard of the reply, then the line saying so.
                text = " ".join(w for w in (str(event.get("heard", "")), text) if w)
                self.reply_text[number] = text
                self._changed.set()
            else:
                self.reply_text[number] = self.reply_text.get(number, "") + text

    # ------------------------------------------------------------------ waiting on it

    async def until(self, ready: Callable[[], bool], timeout: float) -> bool:
        """Wait until `ready()` is true, or the time runs out (False): `timeout` with no audio
        from the receptionist, as audio still coming, however slowly, is an answer on its way."""
        started = self.monotonic()
        while not ready():
            heard = started if self.last_audio is None else max(started, self.last_audio)
            left = heard + timeout - self.monotonic()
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

    def sent_after(self, reply: int) -> int | None:
        """The first reply numbered above `reply` that has gone down the line in full."""
        later = [n for n in self.sent if n > reply]
        return min(later) if later else None

    def known_after(self, reply: int) -> int | None:
        """The first reply numbered above `reply` whose words are all known: written, or gone
        down the line in full."""
        later = [n for n in (*self.written, *self.sent) if n > reply]
        return min(later) if later else None

    def playing(self, reply: int) -> bool:
        """Whether a reply numbered `reply` or above has started playing and not finished."""
        return any(n >= reply and n not in self.played for n in self.first_audio)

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
        if self._quiet is not None:
            self._quiet.cancel()
            self._quiet = None
        self._end_piece()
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

    def _open(self, number: int) -> bool:
        """Whether a reply's audio has started and it is still to finish: not played to its end
        mark, nor gone quiet, nor stopped by a clear."""
        return (
            number in self.first_audio
            and number not in self.played
            and number not in self.sent
            and number not in self._cut
        )

    def _watch_quiet(self) -> None:
        """Time the quiet after the reply now arriving, from when its audio will have played or
        its words were all written, whichever is later: words still being written (the model
        waiting on a tool) aren't quiet, however long the audio has stopped."""
        if self._quiet is not None:
            self._quiet.cancel()
            self._quiet = None
        number = self._reply
        if self.session is None or not self._open(number) or number not in self._written_at:
            return
        since = max(self._until, self._written_at[number])
        loop = asyncio.get_running_loop()
        self._quiet = loop.call_at(since + self.quiet_gap / self.speed, self._went_quiet)

    def _went_quiet(self) -> None:
        """Nothing more of a reply with all its words written has come for `quiet_gap` since its
        audio all played, and its end mark hasn't come: Aura's audio stalled, or ended with no
        end mark. It counts as finished, from when the quiet began."""
        self._quiet = None
        number = self._reply
        if self.session is None or not self._open(number) or number not in self._written_at:
            return
        since = max(self._until, self._written_at[number])
        quiet = max(0.0, asyncio.get_running_loop().time() - since)
        self.gone_quiet[number] = self.played[number] = self.monotonic() - quiet
        self._end_piece()
        self._changed.set()

    def _end_piece(self) -> None:
        """The piece of speech that was arriving is over: note its reply if its audio came in
        slower than it plays, from its first audio to its last."""
        piece, self._piece = self._piece, None
        if piece is not None and piece.slow(self.speed):
            self.slow.add(piece.reply)

    def _return(self, name: str, *, played: bool) -> None:
        number, _, piece = name.partition(".")
        if played and piece == "end" and number.isdigit():
            self.played.setdefault(int(number), self.monotonic())
            self._changed.set()
        if self.session is not None:
            asyncio.ensure_future(self.session.mark(name))


@dataclass
class Arriving:
    """A piece of a reply's speech as its audio comes: when the first and the latest came, and
    how many seconds of audio that is."""

    reply: int
    first: float
    last: float = 0.0
    seconds: float = 0.0

    def came(self, at: float, seconds: float) -> None:
        self.last = at
        self.seconds += seconds

    def slow(self, speed: float) -> bool:
        """Whether it took longer to come than it takes to play, at the line's speed."""
        return self.seconds > 0 and self.last - self.first > self.seconds / speed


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
    # A generated line: from the answer's words being written to its audio, in two parts (the
    # caller's model, then Aura), and from the end of the answer to its audio (0: before it).
    made_ms: float | None = None
    model_ms: float | None = None
    speech_ms: float | None = None
    late_ms: float | None = None

    @property
    def wait_ms(self) -> float | None:
        if self.finished_at is None or self.answered_at is None:
            return None
        return round((self.answered_at - self.finished_at) * 1000, 1)


@dataclass
class Made:
    """A line of the caller's own, ready: its words, audio, where its speech ends, and when the
    model had answered and when Aura had spoken it."""

    text: str
    audio: bytes
    ends: float | None
    answered: float
    ready: float


@dataclass
class OwnLine:
    """A line of the caller's own, being made for one answer: the caller's model, then Aura."""

    reply: int  # the answer it is for
    heard: str  # the answer's words as they were when it started
    started: float
    task: asyncio.Task[Made | None]  # None for the fixed line
    stage: str = "the caller's model"  # where it is: the caller's model, then Aura
    words: str | None = None  # what the model gave, which counts against its limit until said
    said: bool = False


@dataclass
class CallerReport:
    lines: list[SaidLine] = field(default_factory=list)
    audio_bytes: int = 0
    gave_up: bool = False
    hung_up: bool = False
    problems: list[str] = field(default_factory=list)  # a line of their own that couldn't be said
    late_lines: int = 0  # lines of their own not ready in time: the fixed line went instead
    waited_lines: int = 0  # lines of their own waited for, late, with no fixed line left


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
        own_line_seconds: float = OWN_LINE_SECONDS,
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
        self.own_line_seconds = own_line_seconds  # real time, as the model and Aura are
        self.heard: list[tuple[str, str]] = []  # the call as the caller had it, for their model
        self.report = CallerReport()
        self.ended = asyncio.Event()  # the harness sets it when the session has ended the call
        self.error: Exception | None = None  # what stopped the microphone (the spend cap)
        self._queue = bytearray()
        self._queued: list[SaidLine] = []
        self._sent = 0
        self._answer_ended: float | None = None  # when the last answer finished playing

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
            if self._goodbye():
                break  # the receptionist said goodbye: the rest goes unsaid
            if not turn.caller.strip():
                before = self.session.replies
                if not await self._answer_after(before):
                    return
                self._heard_reply(before)
                continue
            if not cut_in:
                await self._pause()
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
            next_line = following.caller if following is not None else None
            silence_next = next_line is not None and not next_line.strip()
            heard, own = await self._hear_answer(said, next_line, think=not silence_next)
            if not heard:
                return
            if own is not None and not await self._follow_up(own, next_line):
                return
        # A moment after the last answer, as a person would; by then a receptionist who has put
        # the call through or said goodbye has ended it.
        await self._sleep(self.pause)
        if not self.ended.is_set() and not self.session.ended_by:
            self.report.hung_up = True
            self.session.hang_up()

    async def _hear_answer(
        self, said: SaidLine, next_line: str | None, *, think: bool
    ) -> tuple[bool, OwnLine | None]:
        """Wait for the answer to `said` to play to the end. With `think`, and a caller's model,
        start on a line of the caller's own as soon as the answer's words are all known, while
        it is still being spoken. Returns whether the call goes on, and that line, being made."""
        replies = said.replies_before
        own: OwnLine | None = None
        if think and self.follow is not None:
            known = await self._wait(
                lambda: (
                    self.line.known_after(replies) is not None
                    or self.line.played_after(replies) is not None
                )
            )
            if not known:
                return False, None
            number = self.line.known_after(replies)
            if number is not None:
                text = self.line.reply_text.get(number, "").strip()
                own = self._own_line([*self.heard, ("receptionist", text)], text, next_line, number)
        if not await self._answer_after(replies, said):
            self._drop(own)
            return False, None
        reply = self._heard_reply(replies)
        played = self.line.played_after(replies)
        if own is not None and (own.reply != played or own.heard != reply):
            # Not the answer that played to the end (it was cut off), or not the words it ended
            # up with (the line broke up): think again about this one.
            self._drop(own)
            own = None
        if think and own is None and self.follow is not None and played is not None:
            own = self._own_line(list(self.heard), reply, next_line, played)
        return True, own

    def _own_line(self, heard: Said, reply: str, next_line: str | None, number: int) -> OwnLine:
        async def make() -> Made | None:
            assert self.follow is not None and self.synthesize is not None
            extra = await self.follow.answer(heard, reply, next_line)
            if extra is None:
                return None
            own.words = extra
            answered = self.line.monotonic()
            own.stage = "Aura"
            extra = word_after_spelling(extra)  # Aura cuts a line off at a final spelling
            try:
                audio, ends = await self.synthesize(extra)
            except SpeakError as exc:
                if next_line is not None:
                    raise  # the fixed line goes instead
                # With no fixed line left, nothing else answers the question: once more.
                self.report.problems.append(
                    f"Aura couldn't say a line of the caller's own ({exc}); it was asked again"
                )
                audio, ends = await self.synthesize(extra)
            return Made(extra, audio, ends, answered, self.line.monotonic())

        own = OwnLine(number, reply, self.line.monotonic(), asyncio.create_task(make()))
        return own

    def _drop(self, own: OwnLine | None) -> None:
        if own is None:
            return
        if not own.task.done():
            own.task.cancel()
        elif not own.task.cancelled():
            own.task.exception()  # looked at, so a failure that no longer matters isn't logged
        self._unsaid(own)

    def _unsaid(self, own: OwnLine) -> None:
        """A line the model gave that won't be said doesn't count against its limit: on 12
        December lines that weren't ready in time did, and the read-back at the end, with no
        fixed line left, was never put to the model."""
        if own.words is not None and not own.said and self.follow is not None:
            own.said = True  # handed back once
            self.follow.unsaid()

    async def _follow_up(self, own: OwnLine, next_line: str | None) -> bool:
        """Lines of the caller's own, while their model has something to say to the answer
        before the next fixed line. False if the call ended or the caller gave up."""
        current: OwnLine | None = own
        while current is not None and not self.ended.is_set():
            answered = self.line.played.get(current.reply, self.line.monotonic())
            if not await self._made(current, answered, waiting=next_line is not None):
                return False
            if not current.task.done():
                self._drop(current)
                self.report.late_lines += 1
                self.report.problems.append(
                    f"a line of the caller's own wasn't ready {self.own_line_seconds:g} s after "
                    f"the answer ended (still at {current.stage}); the fixed line went instead"
                )
                return True
            try:
                made = current.task.result()
            except SpeakError as exc:
                self._unsaid(current)
                self.report.problems.append(f"a line of the caller's own couldn't be said: {exc}")
                return True  # the fixed line, then
            except BudgetStop as exc:  # the spend cap: end the call, as the microphone does
                self.error = exc
                self.ended.set()
                self.session.hang_up()
                return False
            if made is None:
                return True
            if self.ended.is_set():
                self._unsaid(current)
                return False  # ready only once the call was over: never said
            late = max(0.0, made.ready - answered)
            if next_line is None and late > self.own_line_seconds:
                self.report.waited_lines += 1
                self.report.problems.append(
                    f"a line of the caller's own was ready only {late:.1f} s after the answer "
                    "ended; with no fixed line left, the caller waited for it"
                )
            # Not over anything the receptionist says meanwhile, such as asking if they're there.
            quiet = await self._wait(partial(self._quiet, current.reply))
            if not quiet or self.ended.is_set():
                self._unsaid(current)
                return False
            await self._pause()
            current.said = True
            said = self._say(None, made.text, made.audio, made.ends, cut_in=False)
            said.made_ms = round((made.ready - current.started) * 1000, 1)
            said.model_ms = round((made.answered - current.started) * 1000, 1)
            said.speech_ms = round((made.ready - made.answered) * 1000, 1)
            said.late_ms = round(late * 1000, 1)
            if not await self._spoken(said):
                return False
            heard, current = await self._hear_answer(said, next_line, think=True)
            if not heard:
                return False
        if current is not None:
            self._drop(current)
        return not self.ended.is_set()

    async def _made(self, own: OwnLine, answered: float, *, waiting: bool) -> bool:
        """Wait for a line of the caller's own to be ready: until `own_line_seconds` after the
        answer ended while a fixed line is `waiting`, else for as long as the call is up, since
        a person asked something doesn't hang up while they think (the receptionist asks if
        they're still there meanwhile, and in the end says goodbye). False if the call ended."""
        left = answered + self.own_line_seconds - self.line.monotonic()
        ended = asyncio.ensure_future(self.ended.wait())
        try:
            await asyncio.wait(
                {own.task, ended},
                timeout=max(0.0, left) if waiting else None,
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            ended.cancel()
        if self.ended.is_set():
            self._drop(own)
            return False
        return True

    def _goodbye(self) -> bool:
        """Whether the caller hangs up on what the receptionist last said."""
        who, words = self.heard[-1] if self.heard else ("", "")
        return who == "receptionist" and hangs_up(self.script.caller, words)

    def _quiet(self, reply: int) -> bool:
        return not self.line.playing(reply)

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
        if reply is not None:
            self._answer_ended = self.line.played[reply]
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

    async def _pause(self) -> None:
        """The pause before the caller answers: what is left of it since the answer ended, as a
        caller who took a while to think has paused already."""
        ended = self._answer_ended
        since = 0.0 if ended is None else self.line.monotonic() - ended
        await asyncio.sleep(max(0.0, self.pause / self.speed - since))

    async def _sleep_until(self, at: float) -> None:
        wait = at - self.line.monotonic()
        if wait > 0:
            await asyncio.sleep(wait)
