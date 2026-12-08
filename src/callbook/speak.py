"""The receptionist's voice: the reply's text, cut into sentences as it streams, turned into
audio a sentence at a time.

Speech starts on the first complete sentence while the model is still writing the second
(plan, section 4b). A long first sentence is cut at a comma so the first sound isn't held up.
Barge-in stops it: whoever is consuming a `Speaker`'s audio stops, which closes the stream.

Deepgram Aura (developers.deepgram.com, checked 8 December 2026): the WebSocket at /v1/speak
takes `Speak`, `Flush`, `Clear` and `Close` messages and sends audio as binary frames, μ-law or
linear16 at 8 kHz up to 48 kHz; the REST endpoint takes `container=none` for raw audio with no
WAV header, which the docs recommend for phone lines (a header is an audible click)."""

from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncIterator
from typing import Protocol
from urllib.parse import urlencode

from callbook.audio import FRAME_MS, frame_bytes

DEEPGRAM_SPEAK_WS = "wss://api.deepgram.com/v1/speak"
DEEPGRAM_SPEAK_REST = "https://api.deepgram.com/v1/speak"
FLUSH = {"type": "Flush"}
CLEAR = {"type": "Clear"}
CLOSE = {"type": "Close"}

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


def speak_rest_url(*, voice: str = "aura-2-thalia-en", encoding: str, sample_rate: int) -> str:
    query = urlencode(
        {"model": voice, "encoding": encoding, "sample_rate": sample_rate, "container": "none"}
    )
    return f"{DEEPGRAM_SPEAK_REST}?{query}"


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

    def speak(self, text: str) -> AsyncIterator[bytes]:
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

    async def speak(self, text: str) -> AsyncIterator[bytes]:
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
