"""One live call: the caller's audio to the listener, each finished sentence to the conversation,
the reply's sentences to the voice as soon as each is written, the voice's audio back to the
caller, and barge-in when the caller talks over it.

The transport is the caller's side: the browser's WebSocket or Twilio's media stream. It sends
audio, a mark after each spoken piece, and clears audio the caller hasn't heard yet. The browser
page and Twilio both send a mark back when playback reaches it, which is how the session knows
what the caller has actually heard (plan, section 4c). Mark names are `<reply>.<piece>` and
`<reply>.end`; after a clear, Twilio sends back the marks it dropped, and those belong to a
reply that is over, so they are ignored.

Barge-in: the caller's words while a reply is still being written or played stop the model's
stream (closing the turn's generator closes it), stop the voice, clear the caller's buffer, and
tell the conversation the words that were heard. One interim word that the speech-to-text isn't
sure of doesn't: on Thursday's voice run a stray "Zero", a second after the caller had finished,
stopped a reply before it said anything. Real speech brings more words within a moment, and those
stop the reply.

A barge-in that leads nowhere: if no turn follows the caller's words within a few seconds (a
cough, a word the speech-to-text drops again, the line), the stopped reply carries on. A fixed
line is said again; a reply the model was still writing is asked for again, with a note of what
the caller heard; a reply already written in full is said again from the piece that was playing.
Any sound from the caller with no turn after it starts the silence timer again, which the sound
had stopped.

Speech that stalls: each piece has a time limit, for its first audio and then for each gap in
it. Past it, or on the voice's error, the voice starts again on a new connection and the piece
is tried once more; if that fails too, the caller hears a short line saying the line broke up,
the error goes into the call log, and the call goes on. On Thursday's voice run two replies
stopped after their first piece with no error at all, and the caller waited in silence until they
gave up. Audio that is still coming is never cut off, however slowly it comes: a limit on the
whole piece did that on a slow connection, and the retry said the sentence a second time.

Times go into the call log as stages, in milliseconds from the moment the caller finished
speaking: `caller_finished` (with where in the audio their last word ended, and when the audio
started, for the caller's view of the wait), `first_text` (from the conversation), `first_sentence`,
`first_audio` (time to first sound), `reply_sent` and `reply_played`; and `barge_in`."""

from __future__ import annotations

import asyncio
import contextlib
import time as timer
from collections.abc import AsyncGenerator, Callable
from contextlib import aclosing
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from callbook.audio import AudioFormat, Framer
from callbook.brain import Conversation, Event, Say, ToolRan, TurnEnded
from callbook.listen import CallerFinished, Listener, ListenError, ListenEvent, SpeechStarted, Words
from callbook.speak import SentenceSplitter, Speaker, SpeakError, clean_for_speech
from callbook.tools import HandOver

SILENCE_SECONDS = 8.0
MAX_CALL_SECONDS = 300.0  # five minutes: the demo's limit (plan, section 10)
STRAY_CONFIDENCE = 0.6  # one interim word guessed below this doesn't stop a reply
QUIET_SECONDS = 2.5  # after the caller's last sound with no turn, the line counts as quiet again
# From asking for a piece of speech to its first audio, and the longest gap in its audio after.
FIRST_AUDIO_SECONDS = 5.0
BROKE_UP = "Sorry, the line broke up for a moment."
BROKE_UP_AGAIN = f"{BROKE_UP} Could you say that again?"
BROKE_UP_HELP = f"{BROKE_UP} How can I help?"


class SpeechFailed(Exception):
    """A piece of speech failed on both tries."""


class Transport(Protocol):
    """The caller's side of a call."""

    format: AudioFormat

    async def send_audio(self, audio: bytes) -> None:
        """Reply audio, in the call's format, with no header."""
        ...

    async def send_mark(self, name: str) -> None:
        """Ask to be told, with the same name, when playback reaches this point."""
        ...

    async def clear(self) -> None:
        """Drop audio sent but not yet played."""
        ...

    async def send_event(self, event: dict[str, Any]) -> None:
        """What is happening, for a page to show: transcript, tools, hand-over."""
        ...


@runtime_checkable
class FollowsTurns(Protocol):
    """A listener that wants to know when the receptionist has finished speaking, like the
    scripted caller, which waits for its turn."""

    def receptionist_done(self) -> None: ...


@dataclass
class Piece:
    """Some of a reply spoken in one go, and how long its audio lasts."""

    text: str
    seconds: float = 0.0
    sentences: int = 1  # how many of the reply's sentences it holds


@dataclass
class Reply:
    number: int
    caller_text: str | None  # None for a fixed line (the greeting, a silence prompt)
    pieces: list[Piece] = field(default_factory=list)
    played: int = 0  # pieces whose mark has come back
    playing_since: float | None = None  # when the piece now playing started
    started: bool = False  # the conversation has the caller's words
    finished: bool = False  # the end mark is back: all of it was played
    handover: HandOver | None = None
    task: asyncio.Task[None] | None = None
    fixed: str | None = None  # a fixed line's words
    sentences: list[str] = field(default_factory=list)  # all it has to say, as written
    complete: bool = False  # the model's reply is written in full, and in the history
    heard_before: str = ""  # said again: what the caller had heard of it already

    def heard(self, now: float) -> str:
        """The pieces played to the end, and the share of the current one that time allows."""
        words = [self.heard_before, *(piece.text for piece in self.pieces[: self.played])]
        if self.played < len(self.pieces) and self.playing_since is not None:
            piece = self.pieces[self.played]
            if piece.seconds > 0:
                share = min(1.0, max(0.0, (now - self.playing_since) / piece.seconds))
                cut = piece.text.split()
                words.append(" ".join(cut[: int(len(cut) * share)]))
        return " ".join(w for w in words if w)


@dataclass(frozen=True)
class Cut:
    """A reply the caller's words stopped, until it's clear whether a turn follows them."""

    reply: Reply
    heard: str


@dataclass(frozen=True)
class CallResult:
    call_id: str
    outcome: str
    handover: HandOver | None
    ended_by: str


class CallSession:
    def __init__(
        self,
        conversation: Conversation,
        listener: Listener,
        speaker: Speaker,
        transport: Transport,
        *,
        silence_seconds: float = SILENCE_SECONDS,
        quiet_seconds: float = QUIET_SECONDS,
        speech_seconds: float = FIRST_AUDIO_SECONDS,
        max_seconds: float = MAX_CALL_SECONDS,
        stt_model: str | None = None,
        tts_voice: str | None = None,
        monotonic: Callable[[], float] = timer.perf_counter,
    ) -> None:
        self.conversation = conversation
        self.recorder = conversation.recorder
        self.listener = listener
        self.speaker = speaker
        self.transport = transport
        self.format = transport.format
        self.silence_seconds = silence_seconds
        self.quiet_seconds = quiet_seconds
        self.speech_seconds = speech_seconds
        self.max_seconds = max_seconds
        self.stt_model = stt_model  # given only for real speech services, which are billed
        self.tts_voice = tts_voice
        self.monotonic = monotonic
        self.reply: Reply | None = None
        self.replies = 0
        self.audio_in = 0
        self.tts_characters = 0
        self.ended_by = ""
        self._ended = asyncio.Event()
        self._listener_done = False
        self._turn_started: float | None = None
        self._first_audio_logged = True
        self._carried: list[str] = []
        self._cut: Cut | None = None
        self._silence: asyncio.Task[None] | None = None
        self._quiet: asyncio.Task[None] | None = None

    @property
    def speaking(self) -> bool:
        """A reply is being written, spoken or played."""
        return self.reply is not None and not self.reply.finished

    # ------------------------------------------------------------------ from the transport

    async def audio(self, chunk: bytes) -> None:
        """The caller's audio, in the call's format."""
        if self.audio_in == 0:
            self.recorder.stage("audio_start")
        self.audio_in += len(chunk)
        await self.listener.send(chunk)

    async def mark(self, name: str) -> None:
        """Playback reached a mark."""
        number, _, piece = name.partition(".")
        reply = self.reply
        if reply is None or number != str(reply.number) or reply.finished:
            return  # a cleared reply's mark, sent back after the clear
        if piece == "end":
            reply.finished = True
            if reply.caller_text is not None:
                self._stage("reply_played")
            await self._after_reply(reply)
        elif piece.isdigit():
            reply.played = max(reply.played, int(piece) + 1)
            reply.playing_since = self.monotonic()

    def hang_up(self) -> None:
        self._end("caller hung up")

    # ------------------------------------------------------------------ the call

    async def run(self) -> CallResult:
        listening = asyncio.create_task(self._listen())
        try:
            await self._say_fixed(self.conversation.greeting())
            try:
                await asyncio.wait_for(self._ended.wait(), self.max_seconds)
            except TimeoutError:
                self.recorder.stage("time_limit", seconds=self.max_seconds)
                self._end("time limit")
        finally:
            await self._shut_down(listening)
        return CallResult(
            self.recorder.id,
            self.conversation.outcome(),
            self.conversation.tools.handover,
            self.ended_by,
        )

    async def _listen(self) -> None:
        try:
            async for event in self.listener.events():
                await self._heard(event)
        except ListenError as exc:
            self.recorder.error(f"speech-to-text: {exc}")
            self._end("speech-to-text failed")
            return
        self._listener_done = True
        if not self.speaking:
            self._end("caller finished")

    async def _heard(self, event: ListenEvent) -> None:
        if isinstance(event, SpeechStarted):
            self._cancel_silence()
            self._watch_quiet()
        elif isinstance(event, Words):
            self._cancel_silence()
            self._watch_quiet()
            if event.text and self.speaking:
                if _stray(event):
                    self.recorder.stage("stray_word", text=event.text, confidence=event.confidence)
                else:
                    await self._barge_in(event.text)
            await self.transport.send_event(
                {"type": "caller", "text": event.text, "final": event.final}
            )
        elif isinstance(event, CallerFinished):
            self._cancel_silence()
            self._cancel_quiet()
            if self.speaking:
                await self._barge_in(event.text)
            self._settle()
            text = " ".join([*self._carried, event.text])
            self._carried = []
            self._turn_started = self.monotonic()
            self._first_audio_logged = False
            data: dict[str, Any] = {"by": event.by}
            if event.last_word_end is not None:
                data["last_word_end_ms"] = round(event.last_word_end * 1000, 1)
            self.recorder.stage("caller_finished", **data)
            await self.transport.send_event({"type": "turn", "text": text})
            if not self.conversation.ended:
                reply = self._next_reply(text)
                self._play_reply(reply, self._think(reply, self.conversation.turn(text)))

    # ------------------------------------------------------------------ replies

    def _next_reply(self, caller_text: str | None, **details: Any) -> Reply:
        self.replies += 1
        return Reply(self.replies, caller_text, **details)

    def _play_reply(self, reply: Reply, lines: AsyncGenerator[str, None]) -> None:
        self.reply = reply
        reply.task = asyncio.create_task(self._play(reply, lines))

    async def _say_fixed(self, text: str) -> None:
        """A line that needs no model: the greeting, or a prompt after silence."""
        number = self.replies + 1
        await self.transport.send_event({"type": "agent", "reply": number, "text": text})
        await self._written(number)
        self._play_reply(self._next_reply(None, fixed=text), self._lines([text]))

    async def _lines(self, sentences: list[str]) -> AsyncGenerator[str, None]:
        for sentence in sentences:
            yield sentence

    async def _think(
        self, reply: Reply, turn: AsyncGenerator[Event, None]
    ) -> AsyncGenerator[str, None]:
        """The conversation's reply, as sentences to speak, while it is still being written."""
        splitter = SentenceSplitter()
        first = True
        reply.started = True
        async with aclosing(turn) as events:
            async for event in events:
                if isinstance(event, Say):
                    await self.transport.send_event(
                        {"type": "agent", "reply": reply.number, "text": event.text}
                    )
                    for sentence in splitter.push(event.text):
                        if first:
                            first = False
                            self._stage("first_sentence")
                        reply.sentences.append(sentence)
                        yield sentence
                elif isinstance(event, ToolRan):
                    await self.transport.send_event(
                        {
                            "type": "tool",
                            "name": event.name,
                            "arguments": event.arguments,
                            "ok": event.result.ok,
                            "result": event.result.data,
                        }
                    )
                elif isinstance(event, TurnEnded):
                    # The reply is in the history now; note it and its last words at once, in
                    # case a barge-in stops this before the words are spoken.
                    reply.handover = event.handover
                    reply.complete = not event.failed
                    await self._written(reply.number)
                    rest = splitter.flush()
                    if rest:
                        reply.sentences.append(rest)
                        if first:
                            first = False
                            self._stage("first_sentence")
                        yield rest
        rest = splitter.flush()
        if rest:
            reply.sentences.append(rest)
            yield rest

    async def _play(self, reply: Reply, lines: AsyncGenerator[str, None]) -> None:
        """Speak sentences as they come. The first goes alone, so the first sound waits for
        nothing else; after it, sentences already waiting when the voice is free go together,
        which is fewer requests to the voice and fewer flushes (see speak.py)."""
        queue: asyncio.Queue[str | None] = asyncio.Queue()

        async def write() -> None:
            try:
                async with aclosing(lines) as sentences:
                    async for sentence in sentences:
                        queue.put_nowait(sentence)
            finally:
                queue.put_nowait(None)

        writing = asyncio.create_task(write())
        try:
            done = False
            while not done:
                first = await queue.get()
                if first is None:
                    break
                parts = [first]
                while reply.pieces and not queue.empty():
                    more = queue.get_nowait()
                    if more is None:
                        done = True
                        break
                    parts.append(more)
                await self._speak(reply, clean_for_speech(" ".join(parts)), sentences=len(parts))
            await writing  # an error while writing the reply surfaces here
            if reply.caller_text is not None:
                self._stage("reply_sent")
            await self.transport.send_mark(f"{reply.number}.end")
        except SpeechFailed as exc:
            await self._broke_up(reply, writing, str(exc))
        except Exception as exc:
            self.recorder.error(f"reply: {type(exc).__name__}: {exc}")
            await self.transport.send_event({"type": "error", "message": str(exc)})
            self._end("error")
        finally:
            if not writing.done():
                writing.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await writing

    async def _speak(self, reply: Reply, text: str, *, sentences: int = 1, tries: int = 2) -> None:
        if not text:
            return
        piece = Piece(text, sentences=sentences)
        index = len(reply.pieces)
        reply.pieces.append(piece)
        for attempt in range(1, tries + 1):
            self.tts_characters += len(text)  # billed for each try
            try:
                await self._voice(reply, piece, text)
                break
            except SpeakError as exc:
                await self._reset_voice()
                if attempt == tries:
                    raise SpeechFailed(str(exc)) from exc
                self.recorder.stage("speech_retry", reply=reply.number, piece=index, why=str(exc))
        await self.transport.send_mark(f"{reply.number}.{index}")

    async def _voice(self, reply: Reply, piece: Piece, text: str) -> None:
        """One try at a piece: its audio to the caller, within the time limit, which is for the
        first audio and then for each wait for more. Audio that keeps coming plays on, however
        slowly: on the second live voice run of 12 December a slow connection brought a reply's
        audio at less than real time, a limit on the whole piece stopped it at 31 seconds while
        it was still coming, and the retry said the whole sentence again."""
        loop = asyncio.get_running_loop()
        framer = Framer(self.format.frame_bytes)
        started = False
        try:
            async with asyncio.timeout(self.speech_seconds) as limit:
                async with aclosing(self.speaker.speak(text)) as audio:
                    async for chunk in audio:
                        started = True
                        limit.reschedule(loop.time() + self.speech_seconds)
                        for frame in framer.push(chunk):
                            await self._send_audio(reply, piece, frame)
                        # The wait is for the voice, not for the caller's side taking the audio.
                        limit.reschedule(loop.time() + self.speech_seconds)
        except TimeoutError as exc:
            if started:
                raise SpeakError(f"no more audio for {self.speech_seconds:g} seconds") from exc
            raise SpeakError(f"no audio for {self.speech_seconds:g} seconds") from exc
        tail = framer.flush()
        if len(tail) % self.format.sample_width:
            tail += b"\x00"  # never half a 16-bit sample
        if tail:
            await self._send_audio(reply, piece, tail)

    async def _reset_voice(self) -> None:
        reset = getattr(self.speaker, "reset", None)
        if reset is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(reset(), 2.0)

    async def _broke_up(self, reply: Reply, writing: asyncio.Task[None], problem: str) -> None:
        """A piece failed on both tries: say the line broke up, rather than go quiet, and carry
        on from there. The caller heard the pieces sent before it."""
        self.recorder.error(f"text-to-speech, tried twice: {problem}")
        if not writing.done():
            writing.cancel()  # stops the model too
            with contextlib.suppress(asyncio.CancelledError):
                await writing
        heard = " ".join(piece.text for piece in reply.pieces[:-1])
        if self.conversation.ended:
            line = BROKE_UP
        elif reply.caller_text is None:
            line = BROKE_UP_HELP
        else:
            line = BROKE_UP_AGAIN
        if reply.caller_text is None:
            if heard:
                self.recorder.agent_said(heard, interrupted=True)
            self.recorder.agent_said(line)
        else:
            self.conversation.line_broke(heard, line)
        reply.fixed = line  # if noise stops it, it's this that's said again
        self.recorder.stage("speech_fallback", reply=reply.number)
        # The reply's words so far were never all heard: the page keeps those that were, then
        # this line.
        await self.transport.send_event(
            {"type": "agent", "reply": reply.number, "text": line, "broke_up": True, "heard": heard}
        )
        await self._written(reply.number)
        try:
            await self._speak(reply, line, tries=1)
        except SpeechFailed as exc:
            self.recorder.error(f"text-to-speech, saying the line broke up: {exc}")
            await self.transport.send_event({"type": "error", "message": str(exc)})
            self._end("speech failed")
            return
        await self.transport.send_mark(f"{reply.number}.end")

    async def _send_audio(self, reply: Reply, piece: Piece, frame: bytes) -> None:
        if reply.playing_since is None:
            reply.playing_since = self.monotonic()  # the caller starts hearing it about now
        if not self._first_audio_logged and reply.caller_text is not None:
            self._first_audio_logged = True
            self._stage("first_audio")
        piece.seconds += self.format.seconds(len(frame))
        await self.transport.send_audio(frame)

    async def _after_reply(self, reply: Reply) -> None:
        if isinstance(self.listener, FollowsTurns):
            self.listener.receptionist_done()
        if self.conversation.ended:
            await self._finish_conversation()
        elif self._listener_done:
            self._end("caller finished")
        else:
            self._start_silence()

    async def _finish_conversation(self) -> None:
        handover = self.conversation.tools.handover
        if handover is not None:
            await self.transport.send_event(
                {
                    "type": "handover",
                    "to": handover.to,
                    "phone": handover.phone,
                    "reason": handover.reason,
                    "summary": handover.summary,
                }
            )
            self._end("handover")
        elif self.conversation.silent_end:
            self._end("silence")
        else:
            self._end("the receptionist ended the call")

    # ------------------------------------------------------------------ barge-in

    async def _barge_in(self, words: str) -> None:
        reply = self.reply
        if reply is None or reply.finished:
            return
        heard = reply.heard(self.monotonic())
        self.reply = None
        if reply.task is not None and not reply.task.done():
            reply.task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await reply.task
        await self.transport.clear()
        self.recorder.stage(
            "barge_in", reply=reply.number, heard_words=len(heard.split()), words=words
        )
        self._settle()
        self._cut = Cut(reply, heard)
        await self.transport.send_event({"type": "barge_in", "heard": heard})
        if self.conversation.ended:
            self._settle()
            await self._finish_conversation()  # the hand-over or goodbye still stands

    def _settle(self) -> None:
        """A turn follows the barge-in (or the call ends): what was heard of the stopped reply
        goes into the call's record."""
        cut, self._cut = self._cut, None
        if cut is None:
            return
        reply = cut.reply
        if reply.caller_text is None:
            self.recorder.agent_said(cut.heard, interrupted=True)
        elif reply.started:
            self.conversation.interrupted(cut.heard)
        else:
            # Interrupted before the conversation even saw the caller's words: keep them for
            # the next turn, so nothing they said is lost.
            self._carried.append(reply.caller_text)

    async def _carry_on(self, cut: Cut) -> None:
        """No turn followed the barge-in: the reply it stopped carries on."""
        reply = cut.reply
        self.recorder.stage("carry_on", reply=reply.number, heard_words=len(cut.heard.split()))
        if reply.fixed is not None:
            self.recorder.agent_said(cut.heard, interrupted=True)
            self.recorder.agent_said(reply.fixed)
            await self._say_fixed(reply.fixed)
            return
        assert reply.caller_text is not None
        if not reply.started:
            # Stopped before the conversation had the caller's words: give them to it now.
            text = " ".join([*self._carried, reply.caller_text])
            self._carried = []
            again = self._next_reply(text)
            await self._resumed(again)
            self._play_reply(again, self._think(again, self.conversation.turn(text)))
            return
        if not reply.complete:
            again = self._next_reply(reply.caller_text, started=True)
            await self._resumed(again)
            self._play_reply(again, self._think(again, self.conversation.resume(cut.heard)))
            return
        # Written in full: say it again from the first sentence of the piece that was playing.
        spoken = sum(piece.sentences for piece in reply.pieces[: reply.played])
        rest = reply.sentences[spoken:]
        if not rest:
            await self._after_reply(reply)  # all of it was heard; only the end mark was due
            return
        self.recorder.agent_said(cut.heard, interrupted=True)
        self.recorder.agent_said(" ".join(rest))
        again = self._next_reply(
            reply.caller_text,
            started=True,
            complete=True,
            sentences=list(rest),
            handover=reply.handover,
            heard_before=" ".join(w for w in [reply.heard_before, *reply.sentences[:spoken]] if w),
        )
        await self.transport.send_event(
            {"type": "agent", "reply": again.number, "text": " ".join(rest)}
        )
        await self._written(again.number)
        await self._resumed(again)
        self._play_reply(again, self._lines(rest))

    async def _written(self, number: int) -> None:
        """Tell the page a reply's words are all written, well before its audio has all come
        and played: a listener can start on an answer (the scripted caller does)."""
        await self.transport.send_event({"type": "written", "reply": number})

    async def _resumed(self, reply: Reply) -> None:
        """Tell the page this reply answers the caller's last words, as one after a turn does."""
        await self.transport.send_event({"type": "resumed", "reply": reply.number})

    # ------------------------------------------------------------------ silence and the end

    def _start_silence(self) -> None:
        self._cancel_silence()
        if self.silence_seconds > 0:
            self._silence = asyncio.create_task(self._wait_for_the_caller())

    def _cancel_silence(self) -> None:
        if self._silence is not None:
            self._silence.cancel()
            self._silence = None

    def _watch_quiet(self) -> None:
        """The caller made a sound: if no turn comes of it, carry on as if they hadn't."""
        self._cancel_quiet()
        if self.quiet_seconds > 0:
            self._quiet = asyncio.create_task(self._wait_for_quiet())

    def _cancel_quiet(self) -> None:
        if self._quiet is not None:
            self._quiet.cancel()
            self._quiet = None

    async def _wait_for_quiet(self) -> None:
        await asyncio.sleep(self.quiet_seconds)
        self._quiet = None
        if self._ended.is_set() or self.conversation.ended:
            return
        cut, self._cut = self._cut, None
        if cut is not None:
            await self._carry_on(cut)
        elif not self.speaking:
            self._start_silence()  # the sound had stopped the silence timer

    async def _wait_for_the_caller(self) -> None:
        await asyncio.sleep(self.silence_seconds)
        self._silence = None
        if self.speaking or self.conversation.ended or self._ended.is_set():
            return
        await self._say_fixed(self.conversation.caller_silent())

    def _end(self, why: str) -> None:
        if not self._ended.is_set():
            self.ended_by = why
            self._ended.set()

    async def _shut_down(self, listening: asyncio.Task[None]) -> None:
        self._cancel_silence()
        self._cancel_quiet()
        reply = self.reply
        if reply is not None and reply.task is not None and not reply.task.done():
            heard = reply.heard(self.monotonic())
            reply.task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await reply.task
            if reply.caller_text is not None and reply.started:
                self.conversation.interrupted(heard)  # the log shows what they heard
        self._settle()
        await self.listener.close()
        listening.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await listening
        close = getattr(self.speaker, "close", None)
        if close is not None:
            with contextlib.suppress(Exception):
                await close()
        if self.stt_model is not None and self.tts_voice is not None:
            self.recorder.speech(
                stt_seconds=round(self.format.seconds(self.audio_in), 2),
                tts_characters=self.tts_characters,
                stt_model=self.stt_model,
                tts_voice=self.tts_voice,
            )
        self.recorder.stage("call_ended", by=self.ended_by)
        self.conversation.finish()

    def _stage(self, name: str) -> None:
        if self._turn_started is None:
            return
        self.recorder.stage(name, ms=round((self.monotonic() - self._turn_started) * 1000, 1))


def _stray(words: Words) -> bool:
    """One interim word the speech-to-text isn't sure of: more often noise on the line than the
    caller cutting in. A listener that gives no confidence (the scripted caller) is believed."""
    return (
        not words.final
        and words.confidence is not None
        and words.confidence < STRAY_CONFIDENCE
        and len(words.text.split()) == 1
    )
