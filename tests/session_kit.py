"""Stand-ins for a live call's two ends, for session and full-call tests."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Callable
from typing import Any

from callbook.audio import PHONE, AudioFormat
from callbook.listen import ListenEvent
from callbook.session import CallSession


class QueueListener:
    """A listener the test speaks through: whatever it pushes comes out as listen events."""

    def __init__(self) -> None:
        self.queue: asyncio.Queue[ListenEvent | Exception | None] = asyncio.Queue()
        self.audio = bytearray()
        self.closed = False

    def say(self, *events: ListenEvent) -> None:
        for event in events:
            self.queue.put_nowait(event)

    def fail(self, error: Exception) -> None:
        self.queue.put_nowait(error)

    def finish(self) -> None:
        self.queue.put_nowait(None)

    async def send(self, audio: bytes) -> None:
        self.audio.extend(audio)

    async def events(self) -> AsyncIterator[ListenEvent]:
        while True:
            item = await self.queue.get()
            if item is None:
                return
            if isinstance(item, Exception):
                raise item
            yield item

    async def close(self) -> None:
        self.closed = True
        self.queue.put_nowait(None)


class Playback:
    """The caller's end, as Twilio and the demo page behave: audio plays in order at `speed`
    times real time (0.1 plays a second of audio in a tenth of one), each mark comes back when
    playback reaches it, and a clear drops what is left and sends back the waiting marks at once.
    `log` keeps everything sent, in order."""

    def __init__(self, audio_format: AudioFormat = PHONE, *, speed: float = 0.0) -> None:
        self.format = audio_format
        self.speed = speed
        self.session: CallSession | None = None
        self.log: list[tuple[str, Any]] = []
        self.audio = bytearray()
        self.returned: list[str] = []
        self.hold_marks = False
        self._until = 0.0
        self._waiting: list[tuple[str, asyncio.TimerHandle | None]] = []

    async def send_audio(self, audio: bytes) -> None:
        self.audio.extend(audio)
        self.log.append(("audio", len(audio)))
        now = asyncio.get_running_loop().time()
        self._until = max(self._until, now) + self.format.seconds(len(audio)) * self.speed

    async def send_mark(self, name: str) -> None:
        self.log.append(("mark", name))
        if self.hold_marks:
            self._waiting.append((name, None))
            return
        loop = asyncio.get_running_loop()
        delay = max(0.0, self._until - loop.time())
        handle = loop.call_later(delay, self._played, name)
        self._waiting.append((name, handle))

    async def clear(self) -> None:
        self.log.append(("clear", None))
        self._until = 0.0
        waiting, self._waiting = self._waiting, []
        for name, handle in waiting:
            if handle is not None:
                handle.cancel()
            self._return(name)

    async def send_event(self, event: dict[str, Any]) -> None:
        self.log.append(("event", event))

    def release_marks(self) -> None:
        """Play everything held back."""
        self.hold_marks = False
        waiting, self._waiting = self._waiting, []
        for name, _ in waiting:
            self._return(name)

    def _played(self, name: str) -> None:
        self._waiting = [(n, h) for n, h in self._waiting if n != name]
        self._return(name)

    def _return(self, name: str) -> None:
        self.returned.append(name)
        assert self.session is not None
        asyncio.ensure_future(self.session.mark(name))

    # ------------------------------------------------------------------ reading the log

    def events(self, kind: str) -> list[dict[str, Any]]:
        return [e for k, e in self.log if k == "event" and e["type"] == kind]

    def kinds(self) -> list[str]:
        return [k for k, _ in self.log]


async def until(condition: Callable[[], bool], timeout: float = 3.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("timed out waiting")
        await asyncio.sleep(0.005)
