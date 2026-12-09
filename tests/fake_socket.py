"""A scripted WebSocket for the Deepgram clients: it hands out queued messages, keeps everything
sent to it, and can answer what is sent, the way a provider would."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from callbook.sockets import SocketClosed

Incoming = str | bytes | SocketClosed


class ScriptedSocket:
    def __init__(
        self,
        incoming: Iterable[Incoming | dict[str, Any]] = (),
        *,
        answer: Callable[[ScriptedSocket, str | bytes], None] | None = None,
    ) -> None:
        self.queue: asyncio.Queue[Incoming] = asyncio.Queue()
        self.sent: list[str | bytes] = []
        self.answer = answer
        self.closed = False
        self.url = ""
        self.headers: dict[str, str] = {}
        for item in incoming:
            self.push(item)

    def push(self, item: Incoming | dict[str, Any]) -> None:
        self.queue.put_nowait(json.dumps(item) if isinstance(item, dict) else item)

    def close_with(self, code: int, reason: str = "") -> None:
        self.push(SocketClosed(code, reason, ok=code in (1000, 1001)))

    async def send(self, message: str | bytes) -> None:
        if self.closed:
            raise SocketClosed(1000, "", ok=True)
        self.sent.append(message)
        if self.answer is not None:
            self.answer(self, message)

    async def recv(self) -> str | bytes:
        item = await self.queue.get()
        if isinstance(item, SocketClosed):
            self.closed = True
            self.queue.put_nowait(item)  # every later read sees the close too
            raise item
        return item

    async def close(self) -> None:
        if not self.closed:
            self.closed = True
            self.push(SocketClosed(1000, "", ok=True))

    # ------------------------------------------------------------------ what was sent

    def texts(self) -> list[dict[str, Any]]:
        return [json.loads(m) for m in self.sent if isinstance(m, str)]

    def audio(self) -> bytes:
        return b"".join(m for m in self.sent if isinstance(m, bytes))


def connector(socket: ScriptedSocket) -> Callable[[str, Mapping[str, str]], Any]:
    """A `connect` function that hands out this socket and notes the address and headers."""

    async def connect(url: str, headers: Mapping[str, str]) -> ScriptedSocket:
        socket.url = url
        socket.headers = dict(headers)
        return socket

    return connect
