"""The receptionist's voice: the reply's text, cut into sentences as it streams, turned into
audio a sentence at a time.

Speech starts on the first complete sentence while the model is still writing the second
(plan, section 4b). A long first sentence is cut at a comma so the first sound isn't held up.
Barge-in stops it: whoever is consuming a `Speaker`'s audio stops, which closes the stream.

Deepgram Aura (developers.deepgram.com, checked 8 December 2026): the WebSocket at /v1/speak
takes `Speak`, `Flush`, `Clear` and `Close` messages and sends audio as binary frames, μ-law or
linear16 at 8 kHz up to 48 kHz; the REST endpoint takes `container=none` for raw audio with no
WAV header, which the docs recommend for phone lines (a header is an audible click).

`DeepgramSpeaker` is the live voice, one WebSocket per call. Each sentence is a `Speak` and a
`Flush`; its audio is every binary frame until the server's `Flushed`. Stopping early sends
`Clear`, and the next sentence first drops whatever still arrives until `Cleared`, so no stale
audio leaks into it. Deepgram allows 20 flushes in 60 seconds (docs, "Flush", checked
9 December 2026) and ignores the rest until the window passes, so the speaker keeps count and waits
for a free one rather than losing a sentence; the session joins sentences that are already
waiting into one, which keeps a normal call well under the limit. After a sentence that stalled,
`reset` drops the connection, so the session's retry starts on a fresh one."""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
import time as timer
from collections import deque
from collections.abc import AsyncGenerator, Awaitable, Callable
from typing import Any, Protocol
from urllib.parse import urlencode

from callbook.audio import FRAME_MS, AudioFormat, frame_bytes
from callbook.sockets import Connect, Socket, SocketClosed, SocketError, connect

DEEPGRAM_SPEAK_WS = "wss://api.deepgram.com/v1/speak"
DEEPGRAM_SPEAK_REST = "https://api.deepgram.com/v1/speak"
FLUSH = {"type": "Flush"}
CLEAR = {"type": "Clear"}
CLOSE = {"type": "Close"}
CLEAR_SECONDS = 1.0  # the most to wait on a connection being given up on

# Words that end with a full stop without ending the sentence.
_ABBREVIATIONS = {"e.g.", "i.e.", "mr.", "mrs.", "ms.", "dr.", "st.", "approx.", "no."}
_END = re.compile(r"[.!?]+[\"')\]]*(?=\s)|\n")
_MARKUP = re.compile(r"[*_`#]+|^\s*[-•]\s+", re.MULTILINE)


def speak_message(text: str) -> dict[str, str]:
    return {"type": "Speak", "text": text}


def speak_url(*, voice: str = "aura-2-thalia-en", encoding: str, sample_rate: int) -> str:
    """The streaming TTS address: `mulaw` at 8000 for the phone, `linear16` at 16000 for the
    browser. Voice and format are fixed for the connection's life."""
    query = urlencode({"model": voice, "encoding": encoding, "sample_rate": sample_rate})
    return f"{DEEPGRAM_SPEAK_WS}?{query}"


def speak_rest_url(
    *,
    voice: str = "aura-2-thalia-en",
    encoding: str,
    sample_rate: int,
    base: str = DEEPGRAM_SPEAK_REST,
) -> str:
    query = urlencode(
        {"model": voice, "encoding": encoding, "sample_rate": sample_rate, "container": "none"}
    )
    return f"{base}?{query}"


def clean_for_speech(text: str) -> str:
    """Drop markdown the model shouldn't have written but sometimes does, so it isn't read out."""
    return " ".join(_MARKUP.sub("", text).split())


class SentenceSplitter:
    """Text deltas in, whole sentences out, as soon as each one ends."""

    def __init__(self, *, first_clause_chars: int = 60) -> None:
        self.buffer = ""
        self.first_clause_chars = first_clause_chars
        self.sent_any = False

    def push(self, delta: str) -> list[str]:
        self.buffer += delta
        out: list[str] = []
        while True:
            cut = self._sentence_end()
            if cut is None and not self.sent_any:
                cut = self._first_clause_end()
            if cut is None:
                break
            sentence, self.buffer = self.buffer[:cut].strip(), self.buffer[cut:]
            if sentence:
                out.append(sentence)
                self.sent_any = True
        return out

    def flush(self) -> str | None:
        rest, self.buffer = self.buffer.strip(), ""
        return rest or None

    def _sentence_end(self) -> int | None:
        for match in _END.finditer(self.buffer):
            if match.group() == "\n":
                return match.end()
            word = self.buffer[: match.end()].split()[-1].lower()
            if word in _ABBREVIATIONS:
                continue
            return match.end()
        return None

    def _first_clause_end(self) -> int | None:
        """Cut a long first sentence at a comma, so the first sound doesn't wait for all of it."""
        if len(self.buffer) < self.first_clause_chars:
            return None
        comma = self.buffer.find(", ", 20)
        return comma + 1 if comma != -1 else None


class Speaker(Protocol):
    """Text to speech for one call, in the call's audio format."""

    def speak(self, text: str) -> AsyncGenerator[bytes, None]:
        """Audio for one sentence, in pieces as it is made. Stop iterating to stop it."""
        ...


class FakeSpeaker:
    """Silence as long as the text would take to say (15 characters a second), in 20 ms frames.

    With `realtime`, it takes that long to produce, like audio being played, so a test can
    interrupt it halfway. It counts the characters it was given, as TTS is billed."""

    def __init__(
        self,
        *,
        encoding: str = "mulaw",
        sample_rate: int = 8000,
        chars_per_second: float = 15.0,
        realtime: float = 0.0,
    ) -> None:
        self.encoding = encoding
        self.sample_rate = sample_rate
        self.chars_per_second = chars_per_second
        self.realtime = realtime
        self.characters = 0
        self.spoken: list[str] = []

    async def speak(self, text: str) -> AsyncGenerator[bytes, None]:
        self.characters += len(text)
        self.spoken.append(text)
        width = 1 if self.encoding == "mulaw" else 2
        frame = (b"\xff" if width == 1 else b"\x00") * frame_bytes(
            self.sample_rate, FRAME_MS, width
        )
        count = max(1, round(len(text) / self.chars_per_second * 1000 / FRAME_MS))
        for _ in range(count):
            if self.realtime:
                await asyncio.sleep(FRAME_MS / 1000 * self.realtime)
            yield frame


class SpeakError(Exception):
    """Text-to-speech failed: the voice couldn't be reached, or stopped answering."""


class DeepgramSpeaker:
    """Deepgram Aura over its WebSocket, for one call. Connects on the first sentence, and again
    if the connection has dropped since."""

    def __init__(
        self,
        open_socket: Callable[[], Awaitable[Socket]],
        *,
        voice: str = "aura-2-thalia-en",
        timeout: float = 10.0,
        flush_limit: int = 20,
        flush_window: float = 60.0,
        monotonic: Callable[[], float] = timer.monotonic,
    ) -> None:
        self.open_socket = open_socket
        self.voice = voice
        self.timeout = timeout
        self.flush_limit = flush_limit
        self.flush_window = flush_window
        self.monotonic = monotonic
        self.characters = 0
        self.spoken: list[str] = []
        self.warnings: list[str] = []
        self.request_id: str | None = None
        self.flush_waits = 0
        self._socket: Socket | None = None
        self._needs_clear = False
        self._flushes: deque[float] = deque()

    @classmethod
    def deepgram(
        cls,
        api_key: str,
        audio_format: AudioFormat,
        *,
        voice: str = "aura-2-thalia-en",
        connect: Connect = connect,
        **kw: Any,
    ) -> DeepgramSpeaker:
        url = speak_url(
            voice=voice, encoding=audio_format.encoding, sample_rate=audio_format.sample_rate
        )
        headers = {"Authorization": f"Token {api_key}"}

        async def open_socket() -> Socket:
            return await connect(url, headers)

        return cls(open_socket, voice=voice, **kw)

    async def speak(self, text: str) -> AsyncGenerator[bytes, None]:
        text = text.strip()
        if not text:
            return
        socket = await self._connected()
        if self._needs_clear:
            await self._drop_until(socket, "Cleared")
        await self._wait_for_a_flush()
        try:
            await socket.send(json.dumps(speak_message(text)))
            await socket.send(json.dumps(FLUSH))
        except SocketClosed as exc:
            self._socket = None
            raise SpeakError(f"Aura closed the connection: {exc}") from exc
        self.characters += len(text)
        self.spoken.append(text)
        finished = False
        try:
            while True:
                message = await self._next(socket)
                if isinstance(message, bytes):
                    if message:
                        yield message
                elif message.get("type") == "Flushed":
                    finished = True
                    return
        finally:
            if not finished and self._socket is socket:
                # Stopped early (barge-in): stop Aura generating, and drop the rest next time.
                # A connection that won't take even that is no use for the next sentence.
                self._needs_clear = True
                try:
                    await asyncio.wait_for(socket.send(json.dumps(CLEAR)), CLEAR_SECONDS)
                except (SocketClosed, TimeoutError):
                    self._socket = None

    async def close(self) -> None:
        socket, self._socket = self._socket, None
        if socket is None:
            return
        with contextlib.suppress(SocketClosed):
            await socket.send(json.dumps(CLOSE))
        with contextlib.suppress(SocketClosed, OSError):
            await socket.close()

    async def reset(self) -> None:
        """Drop the connection without waiting on it: the next sentence opens a new one, with
        nothing left to clear and the flush count of its own."""
        socket, self._socket = self._socket, None
        self._needs_clear = False
        self._flushes.clear()
        if socket is not None:
            with contextlib.suppress(SocketClosed, OSError, TimeoutError):
                await asyncio.wait_for(socket.close(), CLEAR_SECONDS)

    # ------------------------------------------------------------------ internals

    async def _connected(self) -> Socket:
        if self._socket is None:
            try:
                self._socket = await self.open_socket()
            except SocketError as exc:
                raise SpeakError(f"couldn't reach Aura: {exc}") from exc
            self._needs_clear = False
        return self._socket

    async def _next(self, socket: Socket) -> bytes | dict[str, Any]:
        """The next audio frame, or the next control message worth acting on. Metadata and
        warnings are kept, not returned."""
        while True:
            try:
                raw = await asyncio.wait_for(socket.recv(), self.timeout)
            except SocketClosed as exc:
                self._socket = None
                raise SpeakError(f"Aura closed the connection: {exc}") from exc
            except TimeoutError as exc:
                self._socket = None
                raise SpeakError(f"no audio from Aura for {self.timeout:g} seconds") from exc
            if isinstance(raw, bytes):
                return raw
            message: dict[str, Any] = json.loads(raw)
            kind = message.get("type")
            if kind == "Metadata":
                self.request_id = message.get("request_id")
            elif kind == "Warning":
                self.warnings.append(f"{message.get('code')}: {message.get('description')}")
            else:
                return message

    async def _drop_until(self, socket: Socket, kind: str) -> None:
        while True:
            message = await self._next(socket)
            if isinstance(message, dict) and message.get("type") == kind:
                self._needs_clear = False
                return

    async def _wait_for_a_flush(self) -> None:
        now = self.monotonic()
        while self._flushes and self._flushes[0] <= now - self.flush_window:
            self._flushes.popleft()
        if len(self._flushes) >= self.flush_limit:
            self.flush_waits += 1
            await asyncio.sleep(self._flushes[0] + self.flush_window - now)
            self._flushes.popleft()
        self._flushes.append(self.monotonic())
