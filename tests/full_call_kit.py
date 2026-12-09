"""Replayed calls for the full-call tests: the caller's audio, made to match a recorded Deepgram
stream's timing, and the caller's end of the line, played by the test the way Twilio or the demo
page behaves."""

from __future__ import annotations

import base64
import json
import math
import sys
from array import array
from pathlib import Path
from typing import Any

from starlette.testclient import WebSocketTestSession

from callbook.audio import AudioFormat, frames, pcm_to_ulaw
from callbook.listen import CallerFinished, Recorded, TurnDetector, read_recording

FIXTURES = Path(__file__).parent / "fixtures"


def recording(name: str) -> list[Recorded]:
    return read_recording(FIXTURES / f"{name}.jsonl")


def caller_audio(stream: list[Recorded], audio_format: AudioFormat) -> bytes:
    """Speech (a 180 Hz tone that wobbles like a voice) wherever the stream's final results say
    the caller spoke, silence elsewhere, a little longer than the last message, in the call's
    format. Thursday's recordings replace it with Aura-made caller audio."""
    spans = sorted(
        (m["start"], m["start"] + m["duration"])
        for m in (r.message for r in stream)
        if m.get("type") == "Results" and m.get("is_final")
    )
    rate = audio_format.sample_rate
    count = int((max(r.audio_s for r in stream) + 0.3) * rate)
    samples = array("h", bytes(2 * count))
    for start, end in spans:
        for i in range(int(start * rate), min(count, int(end * rate))):
            t = i / rate
            wobble = 0.7 + 0.3 * math.sin(2 * math.pi * 3 * t)
            samples[i] = int(6000 * wobble * math.sin(2 * math.pi * 180 * t))
    if sys.byteorder == "big":
        samples.byteswap()
    pcm = samples.tobytes()
    return pcm_to_ulaw(pcm) if audio_format.encoding == "mulaw" else pcm


def turn_ends(stream: list[Recorded], audio_format: AudioFormat) -> list[int]:
    """Where in the audio each caller turn has been heard to the end, in bytes, rounded up to
    whole 20 ms frames: the caller stops there and waits for the reply."""
    detector = TurnDetector()
    size = audio_format.frame_bytes
    ends = []
    for entry in stream:
        if any(isinstance(e, CallerFinished) for e in detector.feed(entry.message)):
            at = entry.audio_s * audio_format.bytes_per_second
            ends.append(math.ceil(at / size) * size)
    return ends


class Closed(Exception):
    pass


class TwilioCaller:
    """Twilio's side of a media stream: `connected` and `start`, the caller's audio as `media`
    messages of 20 ms of base64 μ-law, each mark sent back as playback reaches it (at once here,
    unless held, like audio still playing), and on `clear`, every held mark sent back at once."""

    def __init__(self, ws: WebSocketTestSession, stream_sid: str = "MZreplay") -> None:
        self.ws = ws
        self.stream_sid = stream_sid
        self.received: list[dict[str, Any]] = []
        self.audio = bytearray()  # what the caller heard
        self.payload_sizes: list[int] = []
        self.hold = False
        self.held: list[str] = []
        self.sequence = 0
        self.chunks = 0

    def _send(self, message: dict[str, Any]) -> None:
        self.sequence += 1
        self.ws.send_text(json.dumps({**message, "sequenceNumber": str(self.sequence)}))

    def start(self, call_sid: str, parameters: dict[str, str]) -> None:
        self._send({"event": "connected", "protocol": "Call", "version": "1.0.0"})
        self._send(
            {
                "event": "start",
                "streamSid": self.stream_sid,
                "start": {
                    "accountSid": "ACreplay",
                    "streamSid": self.stream_sid,
                    "callSid": call_sid,
                    "tracks": ["inbound"],
                    "mediaFormat": {"encoding": "audio/x-mulaw", "sampleRate": 8000, "channels": 1},
                    "customParameters": parameters,
                },
            }
        )

    def say(self, audio: bytes) -> None:
        for frame in frames(audio, 160):
            self.chunks += 1
            payload = base64.b64encode(frame).decode()
            self._send(
                {
                    "event": "media",
                    "streamSid": self.stream_sid,
                    "media": {
                        "track": "inbound",
                        "chunk": str(self.chunks),
                        "timestamp": str(self.chunks * 20),
                        "payload": payload,
                    },
                }
            )

    def hang_up(self, call_sid: str) -> None:
        self._send(
            {
                "event": "stop",
                "streamSid": self.stream_sid,
                "stop": {"accountSid": "ACreplay", "callSid": call_sid},
            }
        )

    def until_mark(self, name: str) -> None:
        while True:
            message = self._next()
            if message.get("event") == "mark" and message["mark"]["name"] == name:
                return

    def until_closed(self) -> None:
        try:
            while True:
                self._next()
        except Closed:
            return

    def marks(self) -> list[str]:
        return [m["mark"]["name"] for m in self.received if m.get("event") == "mark"]

    def _next(self) -> dict[str, Any]:
        raw = self.ws.receive()
        if raw["type"] == "websocket.close":
            raise Closed
        message: dict[str, Any] = json.loads(raw["text"])
        self.received.append(message)
        assert message["streamSid"] == self.stream_sid
        kind = message["event"]
        if kind == "media":
            data = base64.b64decode(message["media"]["payload"])
            self.payload_sizes.append(len(data))
            self.audio.extend(data)
        elif kind == "mark":
            name = message["mark"]["name"]
            if self.hold:
                self.held.append(name)
            else:
                self._played(name)
        elif kind == "clear":
            held, self.held, self.hold = self.held, [], False
            for name in held:
                self._played(name)
        return message

    def _played(self, name: str) -> None:
        self._send({"event": "mark", "streamSid": self.stream_sid, "mark": {"name": name}})


class BrowserCaller:
    """The demo page's side: microphone audio as binary 16 kHz PCM frames, reply audio played
    (here, at once), marks sent back, and on `stop`, waiting marks sent back."""

    def __init__(self, ws: WebSocketTestSession) -> None:
        self.ws = ws
        self.events: list[dict[str, Any]] = []
        self.audio = bytearray()
        self.frame_sizes: list[int] = []

    def say(self, audio: bytes) -> None:
        for frame in frames(audio, 640):
            self.ws.send_bytes(frame)

    def hang_up(self) -> None:
        self.ws.send_json({"type": "hangup"})

    def until_mark(self, name: str) -> None:
        while True:
            event = self._next()
            if event.get("type") == "mark" and event["name"] == name:
                return

    def until(self, kind: str) -> dict[str, Any]:
        while True:
            event = self._next()
            if event.get("type") == kind:
                return event

    def of(self, kind: str) -> list[dict[str, Any]]:
        return [e for e in self.events if e["type"] == kind]

    def _next(self) -> dict[str, Any]:
        while True:
            raw = self.ws.receive()
            if raw["type"] == "websocket.close":
                raise Closed
            if raw.get("bytes") is not None:
                self.frame_sizes.append(len(raw["bytes"]))
                self.audio.extend(raw["bytes"])
                continue
            event: dict[str, Any] = json.loads(raw["text"])
            self.events.append(event)
            if event["type"] == "mark":
                self.ws.send_json({"type": "mark", "name": event["name"]})
            return event
