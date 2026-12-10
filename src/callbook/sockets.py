"""A WebSocket to a provider, as small as the two Deepgram clients need it: send text or bytes,
receive the next message, close.

The real connection is the `websockets` library. Its errors become two of ours: `SocketError` when
the connection can't be opened (Deepgram explains a refused handshake in a `dg-error` header), and
`SocketClosed` when an open connection ends, with the close code and reason. Tests give the
clients a scripted socket instead, so no test touches the network.

Certificates are checked against the operating system's trust store (`truststore`, as the
Anthropic SDK's HTTP client does), not OpenSSL's default paths: a Homebrew or python.org Python
on macOS can have no CA file there at all, and every `wss://` connection then fails with
CERTIFICATE_VERIFY_FAILED. `tls_context()` is the same check for the REST calls."""

from __future__ import annotations

import ssl
from collections.abc import Awaitable, Callable, Mapping
from typing import Protocol

import truststore
from websockets.asyncio.client import ClientConnection
from websockets.asyncio.client import connect as ws_connect
from websockets.exceptions import (
    ConnectionClosed,
    ConnectionClosedOK,
    InvalidHandshake,
    InvalidStatus,
)


class SocketError(Exception):
    """The connection couldn't be opened."""


class SocketClosed(Exception):
    """The connection ended. `ok` is a normal close (code 1000 or 1001)."""

    def __init__(self, code: int | None, reason: str, *, ok: bool) -> None:
        super().__init__(f"{code} {reason}".strip() if code is not None else "closed")
        self.code = code
        self.reason = reason
        self.ok = ok


class Socket(Protocol):
    async def send(self, message: str | bytes) -> None: ...

    async def recv(self) -> str | bytes: ...

    async def close(self) -> None: ...


Connect = Callable[[str, Mapping[str, str]], Awaitable[Socket]]


def tls_context() -> ssl.SSLContext:
    """TLS with certificates checked against the system's trust store."""
    return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)


async def connect(url: str, headers: Mapping[str, str], *, open_timeout: float = 5.0) -> Socket:
    """Open a WebSocket with these request headers (Deepgram's `Authorization: Token ...`)."""
    try:
        connection = await ws_connect(
            url,
            additional_headers=dict(headers),
            open_timeout=open_timeout,
            max_size=None,
            ssl=tls_context() if url.startswith("wss://") else None,
        )
    except InvalidStatus as exc:
        response = exc.response
        why = response.headers.get("dg-error") or response.body.decode("utf-8", "replace")
        raise SocketError(f"HTTP {response.status_code}: {why.strip()}".rstrip(": ")) from exc
    except (InvalidHandshake, OSError, TimeoutError) as exc:
        raise SocketError(f"{type(exc).__name__}: {exc}") from exc
    return _WebSocket(connection)


class _WebSocket:
    def __init__(self, connection: ClientConnection) -> None:
        self.connection = connection

    async def send(self, message: str | bytes) -> None:
        try:
            await self.connection.send(message)
        except ConnectionClosed as exc:
            raise _closed(exc) from exc

    async def recv(self) -> str | bytes:
        try:
            return await self.connection.recv()
        except ConnectionClosed as exc:
            raise _closed(exc) from exc

    async def close(self) -> None:
        await self.connection.close()


def _closed(exc: ConnectionClosed) -> SocketClosed:
    frame = exc.rcvd or exc.sent
    code = frame.code if frame is not None else None
    reason = frame.reason if frame is not None else ""
    return SocketClosed(code, reason, ok=isinstance(exc, ConnectionClosedOK))
