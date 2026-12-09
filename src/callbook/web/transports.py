"""The caller's side of a call, as the session sees it: the browser page's WebSocket, or Twilio's
media stream (plan, section 4d). A caller who has gone isn't an error: sends to them are dropped,
and the receiving side ends the call."""

from __future__ import annotations

import base64
import json
from typing import Any

from starlette.websockets import WebSocket, WebSocketDisconnect

from callbook.audio import BROWSER, PHONE, AudioFormat

_GONE = (WebSocketDisconnect, RuntimeError, OSError)


class BrowserTransport:
    """Audio as binary frames of 16 kHz 16-bit PCM; everything else as JSON. The page plays the
    audio, sends a mark back when playback reaches it, and on `stop` drops what is queued and
    sends back the marks it still held, as Twilio does on `clear`."""

    format: AudioFormat = BROWSER

    def __init__(self, websocket: WebSocket) -> None:
        self.websocket = websocket
        self.gone = False

    async def send_audio(self, audio: bytes) -> None:
        if not self.gone:
            try:
                await self.websocket.send_bytes(audio)
            except _GONE:
                self.gone = True

    async def send_mark(self, name: str) -> None:
        await self.send_event({"type": "mark", "name": name})

    async def clear(self) -> None:
        await self.send_event({"type": "stop"})

    async def send_event(self, event: dict[str, Any]) -> None:
        if not self.gone:
            try:
                await self.websocket.send_text(json.dumps(event, ensure_ascii=False))
            except _GONE:
                self.gone = True


class TwilioTransport:
    """Twilio's outbound messages: `media` with base64 μ-law at 8 kHz and no header, `mark`, and
    `clear`. There is no page to show events to, so those go nowhere."""

    format: AudioFormat = PHONE

    def __init__(self, websocket: WebSocket, stream_sid: str) -> None:
        self.websocket = websocket
        self.stream_sid = stream_sid
        self.gone = False

    async def send_audio(self, audio: bytes) -> None:
        payload = base64.b64encode(audio).decode("ascii")
        await self._send(
            {"event": "media", "streamSid": self.stream_sid, "media": {"payload": payload}}
        )

    async def send_mark(self, name: str) -> None:
        await self._send({"event": "mark", "streamSid": self.stream_sid, "mark": {"name": name}})

    async def clear(self) -> None:
        await self._send({"event": "clear", "streamSid": self.stream_sid})

    async def send_event(self, event: dict[str, Any]) -> None:
        return None

    async def _send(self, message: dict[str, Any]) -> None:
        if not self.gone:
            try:
                await self.websocket.send_text(json.dumps(message))
            except _GONE:
                self.gone = True
