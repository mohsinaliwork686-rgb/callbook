"""Stand-ins for Deepgram and Claude on a voice run, so the whole voice harness (the caller in
real time, the live listener and voice clients, the Claude adapter, the spend meter, the
recordings and the results) runs with no network.

`Ears` answers like Deepgram's streaming speech-to-text, by loudness: speech starts at the first
loud frame, and after `endpointing` seconds of quiet the utterance ends with a final result
marked `speech_final`, then after `utterance_end` seconds an `UtteranceEnd`; the k-th utterance
is heard as the script's k-th line. `Mouth` answers like Aura's WebSocket, and can stall as it
did on a slow connection on 12 December: the audio for one sentence stops partway, or comes in
full with no `Flushed` after it. Both carry identifiers shaped like the real ones, so the tests
can check that nothing written keeps them. Claude is the real SDK over a mock transport, playing
each script's own model replies as streamed responses. `tone_voice` is Aura's REST endpoint, and
can be slow over one line."""

from __future__ import annotations

import json
import math
import time
from array import array
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from callbook.audio import AudioFormat, as_pcm, frames, pcm_to_ulaw, peak, silence
from callbook.scripts import CallScript
from callbook.voices import Synthesize
from tests.claude_stream import Recorded, Streamed
from tests.fake_socket import ScriptedSocket

DG_REQUEST_ID = "6f1c2b3a-0d4e-4f5a-9b8c-7d6e5f4a3b2c"
DG_MODEL_UUID = "1dbdfb4d-85b2-4659-9ab0-4b9e6d6e3a10"
AURA_REQUEST_ID = "0a9b8c7d-6e5f-4a3b-2c1d-0e9f8a7b6c5d"
ANTHROPIC_IDS = ("msg_01FakeMessageId", "req_011CFakeRequestId")
IDENTIFIERS = (DG_REQUEST_ID, DG_MODEL_UUID, AURA_REQUEST_ID, *ANTHROPIC_IDS)


def message_id(n: int) -> str:
    return f"{ANTHROPIC_IDS[0]}{n:04d}"


def tone(seconds: float, rate: int, *, lead: float = 0.1) -> bytes:
    """A voice-like tone with a little silence either side, as synthetic speech has."""
    total = int((seconds + 2 * lead) * rate)
    samples = array("h", bytes(2 * total))
    for i in range(int(lead * rate), int((lead + seconds) * rate)):
        t = i / rate
        samples[i] = int(8000 * math.sin(2 * math.pi * 200 * t))
    return samples.tobytes()


def tone_voice(
    characters_per_second: float = 14.0, *, slow: Mapping[str, float] | None = None
) -> tuple[Synthesize, list[tuple[str, str]]]:
    """Aura's REST endpoint as a tone as long as the text, in the format asked for. Also returns
    every (text, voice) it was asked for. A text in `slow` takes that many seconds to come back
    (it is called in a thread at run time, as the real one is)."""
    asked: list[tuple[str, str]] = []

    def synthesize(text: str, voice: str, audio_format: AudioFormat) -> bytes:
        asked.append((text, voice))
        time.sleep((slow or {}).get(text, 0.0))
        pcm = tone(len(text) / characters_per_second, audio_format.sample_rate)
        return pcm_to_ulaw(pcm) if audio_format.encoding == "mulaw" else pcm

    return synthesize, asked


class Ears:
    """One call's speech-to-text, heard by loudness (see the module's docstring)."""

    def __init__(
        self,
        lines: Sequence[str],
        audio_format: AudioFormat,
        *,
        endpointing: float = 0.3,
        utterance_end: float = 1.0,
    ) -> None:
        self.lines = list(lines)
        self.format = audio_format
        self.endpointing = endpointing
        self.utterance_end = utterance_end
        self.position = 0.0
        self.started: float | None = None
        self.ending: float | None = None  # the last word's end, until UtteranceEnd is sent
        self.last_loud = 0.0
        self.heard = 0
        self.audio = bytearray()
        self.closed = False

    def answer(self, socket: ScriptedSocket, message: str | bytes) -> None:
        if isinstance(message, bytes):
            self.audio.extend(message)
            for frame in frames(message, self.format.frame_bytes):
                self._frame(socket, frame)
            return
        data = json.loads(message)
        if data.get("type") == "CloseStream" and not self.closed:
            self.closed = True
            socket.push(
                {
                    "type": "Metadata",
                    "transaction_key": "deprecated",
                    "request_id": DG_REQUEST_ID,
                    "sha256": "ab" * 32,
                    "duration": round(self.position, 3),
                    "channels": 1,
                    "models": [DG_MODEL_UUID],
                    "model_info": {DG_MODEL_UUID: {"name": "general-nova-3", "arch": "nova-3"}},
                }
            )
            socket.close_with(1000)

    def _frame(self, socket: ScriptedSocket, frame: bytes) -> None:
        seconds = self.format.seconds(len(frame))
        if peak(as_pcm(frame, self.format)) > 600:
            if self.started is None:
                self.started = self.position
                socket.push({"type": "SpeechStarted", "channel": [0], "timestamp": self.position})
            self.last_loud = self.position + seconds
            self.ending = None
        elif self.started is not None and self.position - self.last_loud >= self.endpointing:
            socket.push(self._final(self.started, self.last_loud))
            self.started = None
            self.ending = self.last_loud
        elif self.ending is not None and self.position - self.ending >= self.utterance_end:
            socket.push({"type": "UtteranceEnd", "channel": [0, 1], "last_word_end": self.ending})
            self.ending = None
        self.position += seconds

    def _final(self, start: float, end: float) -> dict[str, Any]:
        text = self.lines[self.heard] if self.heard < len(self.lines) else "mm"
        self.heard += 1
        words = text.split()
        step = (end - start) / max(1, len(words))
        timed = [
            {
                "word": w.lower().strip(",.?!"),
                "start": round(start + i * step, 3),
                "end": round(start + (i + 1) * step, 3),
                "confidence": 0.99,
                "punctuated_word": w,
            }
            for i, w in enumerate(words)
        ]
        return {
            "type": "Results",
            "channel_index": [0, 1],
            "start": round(start, 3),
            "duration": round(end - start, 3),
            "is_final": True,
            "speech_final": True,
            "channel": {"alternatives": [{"transcript": text, "confidence": 0.99, "words": timed}]},
            "metadata": {"request_id": DG_REQUEST_ID, "model_uuid": DG_MODEL_UUID},
        }


class Mouth:
    """Aura's WebSocket: Metadata on connecting, then for each Speak and Flush, silent audio as
    long as the text would take to say and `Flushed`; `Clear` answers `Cleared`. A sentence
    with `stall` in it stalls: only `share` of its audio comes, and no `Flushed` (with all of
    it, that is the end mark missing)."""

    def __init__(
        self,
        audio_format: AudioFormat,
        *,
        characters_per_second: float = 30.0,
        stall: str | None = None,
        share: float = 0.5,
    ) -> None:
        self.format = audio_format
        self.characters_per_second = characters_per_second
        self.stall = stall
        self.share = share
        self.spoken: list[str] = []
        self.stalled: list[str] = []
        self._text = ""
        self._flushes = 0

    def open(self) -> ScriptedSocket:
        socket = ScriptedSocket(answer=self.answer)
        socket.push(
            {
                "type": "Metadata",
                "request_id": AURA_REQUEST_ID,
                "model_name": "aura-2-thalia-en",
                "model_version": "2025-04-07.0",
                "model_uuid": DG_MODEL_UUID,
            }
        )
        return socket

    def answer(self, socket: ScriptedSocket, message: str | bytes) -> None:
        data = json.loads(message)
        kind = data["type"]
        if kind == "Speak":
            self._text = data["text"]
            self.spoken.append(self._text)
        elif kind == "Flush":
            seconds = len(self._text) / self.characters_per_second
            count = max(1, round(seconds * 1000 / 20))
            stalls = self.stall is not None and self.stall in self._text
            if stalls:
                self.stalled.append(self._text)
                count = max(1, round(count * self.share))
            for _ in range(count):
                socket.push(silence(self.format, self.format.frame_bytes))
            if not stalls:
                socket.push({"type": "Flushed", "sequence_id": self._flushes})
            self._flushes += 1
        elif kind == "Clear":
            socket.push({"type": "Cleared", "sequence_id": self._flushes})
        elif kind == "Close":
            socket.close_with(1000)


class Deepgram:
    """Hands out an `Ears` for each call, in script order, and a `Mouth` for each voice, which
    stalls on the sentences with `stall` in them (see `Mouth`)."""

    def __init__(
        self,
        scripts: Sequence[CallScript],
        audio_format: AudioFormat,
        *,
        stall: str | None = None,
        share: float = 0.5,
    ) -> None:
        self.format = audio_format
        self.stall = stall
        self.share = share
        self.queue = [[t.caller for t in s.turns if t.caller.strip()] for s in scripts]
        self.ears: list[Ears] = []
        self.mouths: list[Mouth] = []
        self.urls: list[str] = []
        self.headers: list[dict[str, str]] = []

    def connect(self) -> Callable[[str, Mapping[str, str]], Any]:
        async def connect(url: str, headers: Mapping[str, str]) -> ScriptedSocket:
            self.urls.append(url)
            self.headers.append(dict(headers))
            if "/v1/listen" in url:
                ears = Ears(self.queue.pop(0), self.format)
                self.ears.append(ears)
                return ScriptedSocket(answer=ears.answer)
            mouth = Mouth(self.format, stall=self.stall, share=self.share)
            self.mouths.append(mouth)
            return mouth.open()

        return connect


def streamed_replies(scripts: Sequence[CallScript]) -> list[Streamed]:
    """Each script's own model replies, in order, as Claude would stream them."""
    out = []
    for s_index, script in enumerate(scripts):
        for t_index, turn in enumerate(script.turns):
            for r_index, reply in enumerate(turn.replies):
                blocks: list[tuple[str, Any]] = [("thinking", f"sig-{s_index}-{t_index}-{r_index}")]
                if reply.text:
                    blocks.append(("text", reply.text))
                for n, call in enumerate(reply.tool_calls):
                    blocks.append(
                        (
                            "tool_use",
                            (f"toolu_{s_index}{t_index}{r_index}{n}", call.name, call.input),
                        )
                    )
                stop = "tool_use" if reply.tool_calls else "end_turn"
                out.append(Streamed(blocks, stop_reason=stop, cache_read=3_000, cache_write=200))
    return out


def claude_for(scripts: Sequence[CallScript]) -> Recorded:
    return Recorded(
        [*streamed_replies(scripts)], message_id=message_id, request_id=ANTHROPIC_IDS[1]
    )
