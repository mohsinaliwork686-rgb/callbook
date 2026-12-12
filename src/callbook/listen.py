"""Hearing the caller: audio goes to streaming speech-to-text, and this says what they are saying
and when they have finished.

Three events come out. `Words` while the caller speaks (interim guesses, then final text), which
is also the signal for barge-in when the receptionist is talking. `SpeechStarted` from Deepgram's
voice activity detection. And `CallerFinished`, once per turn, with everything they said.

Turn detection follows Deepgram's own guidance (developers.deepgram.com, "Understanding end of
speech detection", checked 8 December 2026): collect the `is_final` transcripts; the caller has
finished when a result has `speech_final: true` (a pause of `endpointing` milliseconds); if an
`UtteranceEnd` message arrives and no `speech_final` has ended the turn, finish on it with what
was collected (it still fires when background noise stops `speech_final`).

One exception: a turn whose words so far end in a letter said on its own ("the surname is C A")
waits for `UtteranceEnd`, the longer quiet, rather than ending at `speech_final`. Someone
spelling a name pauses between letters, and a pause of `endpointing` (300 ms) in the middle of a
surname isn't the end of what they're saying: the receptionist would answer "C A" and the rest
of the letters would talk over the reply. The wait costs at most the difference between the two
settings, and only on turns that end in a letter.

`DeepgramListener` is the live client: audio goes out as binary frames, results come back as
JSON, a `KeepAlive` goes out when no audio has for a few seconds (Deepgram closes an idle stream
after about 12), and `CloseStream` at the end asks for the last results before the socket closes.
Every message it receives is kept with how much audio had been sent when it arrived, which is the
format the replay fake plays back (one JSON object per line), so a recorded call replays with its
original timing against the same audio."""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
import time as timer
from collections.abc import AsyncIterator, Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlencode

from callbook.audio import AudioFormat
from callbook.sockets import Connect, Socket, SocketClosed, SocketError, connect

DEEPGRAM_LISTEN = "wss://api.deepgram.com/v1/listen"
KEEP_ALIVE = {"type": "KeepAlive"}  # send every 3 to 5 s of silence; the socket closes after ~12 s
FINALIZE = {"type": "Finalize"}
CLOSE_STREAM = {"type": "CloseStream"}
_WORD = re.compile(r"[A-Za-z]+")


@dataclass(frozen=True)
class Words:
    text: str
    final: bool
    confidence: float | None = None  # Deepgram's, for the whole guess; None when not given


@dataclass(frozen=True)
class SpeechStarted:
    at: float | None  # seconds into the audio stream


@dataclass(frozen=True)
class CallerFinished:
    text: str
    last_word_end: float | None  # seconds into the audio stream
    by: str  # "speech_final" or "utterance_end"


ListenEvent = Words | SpeechStarted | CallerFinished


class ListenError(Exception):
    """Speech-to-text failed: the stream couldn't open, or closed with an error."""


@dataclass(frozen=True)
class Recorded:
    """One message from Deepgram, and how many seconds of audio had been sent when it came."""

    audio_s: float
    message: dict[str, Any]


def read_recording(path: Path | str) -> list[Recorded]:
    """A recorded stream: one `{"audio_s": ..., "message": {...}}` per line."""
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            data = json.loads(line)
            out.append(Recorded(float(data["audio_s"]), dict(data["message"])))
    return out


def write_recording(path: Path | str, recording: Iterable[Recorded]) -> None:
    lines = [
        json.dumps({"audio_s": r.audio_s, "message": r.message}, ensure_ascii=False)
        for r in recording
    ]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def listen_url(
    *,
    encoding: str,
    sample_rate: int,
    model: str = "nova-3",
    endpointing_ms: int = 300,
    utterance_end_ms: int = 1000,
    language: str = "en",
) -> str:
    """The streaming STT address for raw audio: phone audio is `mulaw` at 8000, the browser's
    `linear16` at 16000. Raw audio needs both encoding and sample rate; `utterance_end_ms`
    needs interim results, and Deepgram accepts 1,000 to 5,000."""
    if not 1000 <= utterance_end_ms <= 5000:
        raise ValueError("utterance_end_ms must be between 1000 and 5000")
    params = {
        "model": model,
        "language": language,
        "encoding": encoding,
        "sample_rate": sample_rate,
        "channels": 1,
        "interim_results": "true",
        "endpointing": endpointing_ms,
        "utterance_end_ms": utterance_end_ms,
        "vad_events": "true",
        "smart_format": "true",
    }
    return f"{DEEPGRAM_LISTEN}?{urlencode(params)}"


def auth_header(api_key: str) -> dict[str, str]:
    return {"Authorization": f"Token {api_key}"}


def ends_in_a_letter(text: str) -> bool:
    """Whether the words end with a letter said on its own, as in spelling: "is c a", "S-P-O"."""
    words = _WORD.findall(text)
    return bool(words) and len(words[-1]) == 1


@dataclass
class TurnDetector:
    """Deepgram's streaming messages in, listen events out. One instance per call."""

    finals: list[str] = field(default_factory=list)
    last_word_end: float | None = None
    held: bool = False  # a speech_final came, but the words end in a letter: wait for more

    def feed(self, message: dict[str, Any]) -> list[ListenEvent]:
        kind = message.get("type")
        if kind == "Results":
            return self._results(message)
        if kind == "UtteranceEnd":
            # last_word_end of -1 means Deepgram had already finalised; nothing new to end,
            # unless a turn is waiting for this message.
            if self.finals and (self.held or message.get("last_word_end", 0) != -1):
                return [self._finish("utterance_end")]
            return []
        if kind == "SpeechStarted":
            at = message.get("timestamp")
            return [SpeechStarted(float(at) if at is not None else None)]
        return []

    def _results(self, message: dict[str, Any]) -> list[ListenEvent]:
        alternatives = message.get("channel", {}).get("alternatives") or [{}]
        best = alternatives[0]
        text = str(best.get("transcript", "")).strip()
        final = bool(message.get("is_final"))
        events: list[ListenEvent] = []
        if text:
            confidence = best.get("confidence")
            events.append(Words(text, final, None if confidence is None else float(confidence)))
            words = best.get("words") or []
            if words and "end" in words[-1]:
                self.last_word_end = float(words[-1]["end"])
            if final:
                self.finals.append(text)
        if message.get("speech_final") and self.finals:
            if ends_in_a_letter(self.finals[-1]):
                self.held = True  # spelling: the turn ends at UtteranceEnd
            else:
                events.append(self._finish("speech_final"))
        return events

    def _finish(self, by: str) -> CallerFinished:
        finished = CallerFinished(" ".join(self.finals), self.last_word_end, by)
        self.finals = []
        self.held = False
        return finished


class Listener(Protocol):
    """Streaming speech-to-text for one call."""

    async def send(self, audio: bytes) -> None:
        """Audio in the encoding and rate the listener was opened with."""
        ...

    def events(self) -> AsyncIterator[ListenEvent]: ...

    async def close(self) -> None: ...


class DeepgramListener:
    """Deepgram's streaming speech-to-text for one call, over its WebSocket."""

    def __init__(
        self,
        socket: Socket,
        audio_format: AudioFormat,
        *,
        keepalive_seconds: float = 4.0,
        close_timeout: float = 3.0,
        monotonic: Callable[[], float] = timer.monotonic,
    ) -> None:
        self.socket = socket
        self.format = audio_format
        self.keepalive_seconds = keepalive_seconds
        self.close_timeout = close_timeout
        self.monotonic = monotonic
        self.audio_bytes = 0
        self.keepalives = 0
        self.request_id: str | None = None
        self.recording: list[Recorded] = []
        self.closed = False
        self._last_sent = monotonic()
        self._lost = False
        self._reading = False
        self._done = asyncio.Event()

    @classmethod
    async def open(
        cls,
        api_key: str,
        audio_format: AudioFormat,
        *,
        model: str = "nova-3",
        endpointing_ms: int = 300,
        utterance_end_ms: int = 1000,
        connect: Connect = connect,
        **kw: Any,
    ) -> DeepgramListener:
        url = listen_url(
            encoding=audio_format.encoding,
            sample_rate=audio_format.sample_rate,
            model=model,
            endpointing_ms=endpointing_ms,
            utterance_end_ms=utterance_end_ms,
        )
        try:
            socket = await connect(url, auth_header(api_key))
        except SocketError as exc:
            raise ListenError(f"couldn't open Deepgram's stream: {exc}") from exc
        return cls(socket, audio_format, **kw)

    @property
    def audio_seconds(self) -> float:
        return self.format.seconds(self.audio_bytes)

    async def send(self, audio: bytes) -> None:
        if self.closed or self._lost or not audio:
            return
        try:
            await self.socket.send(audio)
        except SocketClosed:
            # The reading side reports why the stream ended; sending just stops.
            self._lost = True
            return
        self.audio_bytes += len(audio)
        self._last_sent = self.monotonic()

    async def events(self) -> AsyncIterator[ListenEvent]:
        detector = TurnDetector()
        self._reading = True
        keeper = asyncio.create_task(self._keep_alive())
        try:
            while True:
                try:
                    raw = await self.socket.recv()
                except SocketClosed as closed:
                    if closed.ok or self.closed:
                        return
                    raise ListenError(f"Deepgram closed the stream: {closed}") from closed
                if isinstance(raw, bytes):
                    continue
                try:
                    message = json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise ListenError(
                        f"Deepgram sent something that isn't JSON: {raw[:80]!r}"
                    ) from exc
                self.recording.append(Recorded(round(self.audio_seconds, 3), message))
                if message.get("type") == "Metadata":
                    self.request_id = message.get("request_id")
                for event in detector.feed(message):
                    yield event
        finally:
            keeper.cancel()
            self._done.set()

    async def close(self) -> None:
        """Ask for the last results, give them a moment to arrive, then close the socket."""
        if self.closed:
            await self._close_socket()
            return
        self.closed = True
        with contextlib.suppress(SocketClosed):
            await self.socket.send(json.dumps(CLOSE_STREAM))
        if self._reading:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._done.wait(), self.close_timeout)
        await self._close_socket()

    async def _close_socket(self) -> None:
        with contextlib.suppress(SocketClosed, OSError):
            await self.socket.close()

    async def _keep_alive(self) -> None:
        """Deepgram closes a stream that gets nothing for about 12 seconds. Audio normally
        flows all the time, but a muted microphone or a paused fake shouldn't end the call."""
        while not (self.closed or self._lost):
            wait = self._last_sent + self.keepalive_seconds - self.monotonic()
            if wait > 0:
                await asyncio.sleep(wait)
                continue
            try:
                await self.socket.send(json.dumps(KEEP_ALIVE))  # a text frame, not audio
            except SocketClosed:
                return
            self.keepalives += 1
            self._last_sent = self.monotonic()


class ReplayListener:
    """Plays recorded Deepgram messages through the turn detector.

    Messages are plain dicts, as Deepgram sends them, or `Recorded` ones with the audio time they
    arrived at. Given the audio format, a recorded message is held back until that much audio
    has been sent, so the transcript follows the audio as it would live; without it, the audio
    is only counted. With `seconds_per_message`, it waits between messages instead."""

    def __init__(
        self,
        messages: Iterable[dict[str, Any] | Recorded],
        seconds_per_message: float = 0.0,
        *,
        audio_format: AudioFormat | None = None,
        keep_audio: bool = False,
    ):
        self.messages = list(messages)
        self.delay = seconds_per_message
        self.format = audio_format
        self.keep_audio = keep_audio
        self.audio = bytearray()
        self.audio_bytes = 0
        self.closed = False
        self._more_audio = asyncio.Event()

    @property
    def audio_seconds(self) -> float:
        return self.format.seconds(self.audio_bytes) if self.format else 0.0

    async def send(self, audio: bytes) -> None:
        self.audio_bytes += len(audio)
        if self.keep_audio:
            self.audio.extend(audio)
        self._more_audio.set()

    async def events(self) -> AsyncIterator[ListenEvent]:
        detector = TurnDetector()
        for entry in self.messages:
            if self.closed:
                return
            if self.delay:
                await asyncio.sleep(self.delay)
            message = entry
            if isinstance(entry, Recorded):
                message = entry.message
                if self.format is not None:
                    while self.audio_seconds < entry.audio_s - 1e-9 and not self.closed:
                        self._more_audio.clear()
                        await self._more_audio.wait()
                    if self.closed:
                        return
            assert isinstance(message, dict)
            for event in detector.feed(message):
                yield event

    async def close(self) -> None:
        self.closed = True
        self._more_audio.set()


class ScriptedCaller:
    """A caller who says a script's lines, for the browser demo's `--fake` mode, where nothing
    listens to the microphone. Each line comes after the receptionist has finished speaking
    and a short pause: a few interim words, then the whole line, then the end of the turn. After
    the last line's reply, the caller hangs up."""

    def __init__(
        self, lines: Sequence[str], *, pause: float = 1.0, words_per_second: float = 3.0
    ) -> None:
        self.lines = list(lines)
        self.pause = pause
        self.words_per_second = words_per_second
        self.audio_bytes = 0
        self.closed = False
        self._receptionist_done = asyncio.Event()

    def receptionist_done(self) -> None:
        """The session calls this when a reply has finished playing."""
        self._receptionist_done.set()

    async def send(self, audio: bytes) -> None:
        self.audio_bytes += len(audio)

    async def events(self) -> AsyncIterator[ListenEvent]:
        for line in [*self.lines, None]:
            await self._receptionist_done.wait()
            self._receptionist_done.clear()
            if self.closed:
                return
            await asyncio.sleep(self.pause)
            if line is None:
                return
            words = line.split()
            half = " ".join(words[: max(1, len(words) // 2)])
            yield SpeechStarted(None)
            await asyncio.sleep(len(half.split()) / self.words_per_second)
            yield Words(half, final=False)
            await asyncio.sleep((len(words) - len(half.split())) / self.words_per_second)
            yield Words(line, final=True)
            yield CallerFinished(line, None, "script")

    async def close(self) -> None:
        self.closed = True
        self._receptionist_done.set()
