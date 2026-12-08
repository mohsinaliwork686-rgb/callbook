"""Hearing the caller: audio goes to streaming speech-to-text, and this says what they are saying
and when they have finished.

Three events come out. `Words` while the caller speaks (interim guesses, then final text), which
is also the signal for barge-in when the receptionist is talking. `SpeechStarted` from Deepgram's
voice activity detection. And `CallerFinished`, once per turn, with everything they said.

Turn detection follows Deepgram's own guidance (developers.deepgram.com, "Understanding end of
speech detection", checked 8 December 2026): collect the `is_final` transcripts; the caller has
finished when a result has `speech_final: true` (a pause of `endpointing` milliseconds); if an
`UtteranceEnd` message arrives and no `speech_final` has ended the turn, finish on it with what
was collected (it still fires when background noise stops `speech_final`)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterable
from dataclasses import dataclass, field
from typing import Any, Protocol
from urllib.parse import urlencode

DEEPGRAM_LISTEN = "wss://api.deepgram.com/v1/listen"
KEEP_ALIVE = {"type": "KeepAlive"}  # send every 3 to 5 s of silence; the socket closes after ~12 s
FINALIZE = {"type": "Finalize"}
CLOSE_STREAM = {"type": "CloseStream"}


@dataclass(frozen=True)
class Words:
    text: str
    final: bool


@dataclass(frozen=True)
class SpeechStarted:
    at: float | None  # seconds into the audio stream


@dataclass(frozen=True)
class CallerFinished:
    text: str
    last_word_end: float | None  # seconds into the audio stream
    by: str  # "speech_final" or "utterance_end"


ListenEvent = Words | SpeechStarted | CallerFinished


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


@dataclass
class TurnDetector:
    """Deepgram's streaming messages in, listen events out. One instance per call."""

    finals: list[str] = field(default_factory=list)
    last_word_end: float | None = None

    def feed(self, message: dict[str, Any]) -> list[ListenEvent]:
        kind = message.get("type")
        if kind == "Results":
            return self._results(message)
        if kind == "UtteranceEnd":
            # last_word_end of -1 means Deepgram had already finalised; nothing new to end.
            if self.finals and message.get("last_word_end", 0) != -1:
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
            events.append(Words(text, final))
            words = best.get("words") or []
            if words and "end" in words[-1]:
                self.last_word_end = float(words[-1]["end"])
            if final:
                self.finals.append(text)
        if message.get("speech_final") and self.finals:
            events.append(self._finish("speech_final"))
        return events

    def _finish(self, by: str) -> CallerFinished:
        finished = CallerFinished(" ".join(self.finals), self.last_word_end, by)
        self.finals = []
        return finished


class Listener(Protocol):
    """Streaming speech-to-text for one call."""

    async def send(self, audio: bytes) -> None:
        """Audio in the encoding and rate the listener was opened with."""
        ...

    def events(self) -> AsyncIterator[ListenEvent]: ...

    async def close(self) -> None: ...


class ReplayListener:
    """Plays recorded Deepgram messages through the turn detector, ignoring the audio sent.

    With `seconds_per_message`, it waits between messages, so a test can talk over a reply.
    Messages are plain dicts, as Deepgram sends them (a recording keeps them one per line)."""

    def __init__(self, messages: Iterable[dict[str, Any]], seconds_per_message: float = 0.0):
        self.messages = list(messages)
        self.delay = seconds_per_message
        self.audio_bytes = 0
        self.closed = False

    async def send(self, audio: bytes) -> None:
        self.audio_bytes += len(audio)

    async def events(self) -> AsyncIterator[ListenEvent]:
        detector = TurnDetector()
        for message in self.messages:
            if self.closed:
                return
            if self.delay:
                await asyncio.sleep(self.delay)
            for event in detector.feed(message):
                yield event

    async def close(self) -> None:
        self.closed = True
