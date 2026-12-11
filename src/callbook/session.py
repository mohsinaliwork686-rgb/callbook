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
from callbook.brain import Conversation, Say, ToolRan, TurnEnded
from callbook.listen import CallerFinished, Listener, ListenError, ListenEvent, SpeechStarted, Words
from callbook.speak import SentenceSplitter, Speaker, clean_for_speech
from callbook.tools import HandOver

SILENCE_SECONDS = 8.0
MAX_CALL_SECONDS = 300.0  # five minutes: the demo's limit (plan, section 10)
STRAY_CONFIDENCE = 0.6  # one interim word guessed below this doesn't stop a reply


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

    def heard(self, now: float) -> str:
        """The pieces played to the end, and the share of the current one that time allows."""
        words = [piece.text for piece in self.pieces[: self.played]]
        if self.played < len(self.pieces) and self.playing_since is not None:
            piece = self.pieces[self.played]
            if piece.seconds > 0:
                share = min(1.0, max(0.0, (now - self.playing_since) / piece.seconds))
                cut = piece.text.split()
                words.append(" ".join(cut[: int(len(cut) * share)]))
        return " ".join(w for w in words if w)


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
        self._silence: asyncio.Task[None] | None = None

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
        elif isinstance(event, Words):
            self._cancel_silence()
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
            if self.speaking:
                await self._barge_in(event.text)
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
                self._start_reply(None, caller_text=text)

    # ------------------------------------------------------------------ replies

    def _start_reply(
        self, lines: AsyncGenerator[str, None] | None, *, caller_text: str | None
    ) -> None:
        self.replies += 1
        reply = Reply(self.replies, caller_text)
        if lines is None:
            assert caller_text is not None
            lines = self._think(reply, caller_text)
        self.reply = reply
        reply.task = asyncio.create_task(self._play(reply, lines))

    async def _say_fixed(self, text: str) -> None:
        """A line that needs no model: the greeting, or a prompt after silence."""
        await self.transport.send_event({"type": "agent", "reply": self.replies + 1, "text": text})
        self._start_reply(self._fixed(text), caller_text=None)

    async def _fixed(self, text: str) -> AsyncGenerator[str, None]:
        yield text

    async def _think(self, reply: Reply, text: str) -> AsyncGenerator[str, None]:
        """The conversation's reply, as sentences to speak, while it is still being written."""
        splitter = SentenceSplitter()
        first = True
        reply.started = True
        async with aclosing(self.conversation.turn(text)) as events:
            async for event in events:
                if isinstance(event, Say):
                    await self.transport.send_event(
                        {"type": "agent", "reply": reply.number, "text": event.text}
                    )
                    for sentence in splitter.push(event.text):
                        if first:
                            first = False
                            self._stage("first_sentence")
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
                    reply.handover = event.handover
        rest = splitter.flush()
        if rest:
            if first:
                self._stage("first_sentence")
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
                await self._speak(reply, clean_for_speech(" ".join(parts)))
            await writing  # an error while writing the reply surfaces here
            if reply.caller_text is not None:
                self._stage("reply_sent")
            await self.transport.send_mark(f"{reply.number}.end")
        except Exception as exc:
            self.recorder.error(f"reply: {type(exc).__name__}: {exc}")
            await self.transport.send_event({"type": "error", "message": str(exc)})
            self._end("error")
        finally:
            if not writing.done():
                writing.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await writing

    async def _speak(self, reply: Reply, text: str) -> None:
        if not text:
            return
        piece = Piece(text)
        index = len(reply.pieces)
        reply.pieces.append(piece)
        framer = Framer(self.format.frame_bytes)
        async with aclosing(self.speaker.speak(text)) as audio:
            async for chunk in audio:
                for frame in framer.push(chunk):
                    await self._send_audio(reply, piece, frame)
        tail = framer.flush()
        if len(tail) % self.format.sample_width:
            tail += b"\x00"  # never half a 16-bit sample
        if tail:
            await self._send_audio(reply, piece, tail)
        self.tts_characters += len(text)
        await self.transport.send_mark(f"{reply.number}.{index}")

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
        if reply.caller_text is None:
            self.recorder.agent_said(heard, interrupted=True)
        elif reply.started:
            self.conversation.interrupted(heard)
        else:
            # Interrupted before the conversation even saw the caller's words: keep them for
            # the next turn, so nothing they said is lost.
            self._carried.append(reply.caller_text)
        await self.transport.send_event({"type": "barge_in", "heard": heard})
        if self.conversation.ended:
            await self._finish_conversation()  # the hand-over or goodbye still stands

    # ------------------------------------------------------------------ silence and the end

    def _start_silence(self) -> None:
        self._cancel_silence()
        if self.silence_seconds > 0:
            self._silence = asyncio.create_task(self._wait_for_the_caller())

    def _cancel_silence(self) -> None:
        if self._silence is not None:
            self._silence.cancel()
            self._silence = None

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
        reply = self.reply
        if reply is not None and reply.task is not None and not reply.task.done():
            heard = reply.heard(self.monotonic())
            reply.task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await reply.task
            if reply.caller_text is not None and reply.started:
                self.conversation.interrupted(heard)  # the log shows what they heard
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
