"""The real WebSocket adapter, against a server on 127.0.0.1 started by the test (loopback only,
nothing leaves the machine): headers arrive, messages pass both ways, and close codes and refused
handshakes come back as callbook's own errors."""

from __future__ import annotations

import asyncio
import ssl
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from http import HTTPStatus

import pytest
from websockets.asyncio.server import ServerConnection, serve
from websockets.http11 import Request, Response

from callbook import sockets
from callbook.sockets import SocketClosed, SocketError, connect

Handler = Callable[[ServerConnection], Awaitable[None]]


@asynccontextmanager
async def local_server(
    handler: Handler,
    process_request: Callable[[ServerConnection, Request], Response | None] | None = None,
) -> AsyncIterator[str]:
    async with serve(handler, "127.0.0.1", 0, process_request=process_request) as server:
        port = next(iter(server.sockets)).getsockname()[1]
        yield f"ws://127.0.0.1:{port}/v1/listen"


def test_headers_and_messages_pass_and_a_normal_close_is_ok() -> None:
    seen: dict[str, object] = {}

    async def handler(connection: ServerConnection) -> None:
        assert connection.request is not None
        seen["auth"] = connection.request.headers.get("Authorization")
        seen["first"] = await connection.recv()
        await connection.send('{"type": "Results"}')
        await connection.close(1000, "done")

    async def run() -> tuple[str | bytes, SocketClosed]:
        async with local_server(handler) as url:
            socket = await connect(url, {"Authorization": "Token abc"})
            await socket.send(b"\xff" * 160)
            reply = await socket.recv()
            with pytest.raises(SocketClosed) as closed:
                await socket.recv()
            await socket.close()
            return reply, closed.value

    reply, closed = asyncio.run(run())
    assert seen == {"auth": "Token abc", "first": b"\xff" * 160}
    assert reply == '{"type": "Results"}'
    assert (closed.code, closed.reason, closed.ok) == (1000, "done", True)


def test_an_error_close_keeps_its_code_and_reason() -> None:
    async def handler(connection: ServerConnection) -> None:
        await connection.close(1011, "NET-0001")

    async def run() -> SocketClosed:
        async with local_server(handler) as url:
            socket = await connect(url, {})
            with pytest.raises(SocketClosed) as closed:
                await socket.recv()
            with pytest.raises(SocketClosed):
                await socket.send(b"late")
            return closed.value

    closed = asyncio.run(run())
    assert (closed.code, closed.reason, closed.ok) == (1011, "NET-0001", False)
    assert str(closed) == "1011 NET-0001"


def test_a_refused_handshake_says_why() -> None:
    async def handler(connection: ServerConnection) -> None:  # never reached
        raise AssertionError

    def refuse(connection: ServerConnection, request: Request) -> Response:
        response = connection.respond(HTTPStatus.UNAUTHORIZED, "Unauthorized\n")
        response.headers["dg-error"] = "Invalid credentials."
        return response

    async def run() -> None:
        async with local_server(handler, refuse) as url:
            await connect(url, {"Authorization": "Token wrong"})

    with pytest.raises(SocketError, match="HTTP 401: Invalid credentials."):
        asyncio.run(run())


def test_nothing_listening_is_a_socket_error() -> None:
    async def run() -> None:
        async with local_server(lambda c: c.close()) as url:
            pass  # the server is gone once the block ends
        await connect(url, {}, open_timeout=2)

    with pytest.raises(SocketError):
        asyncio.run(run())


def test_secure_sockets_check_certificates_against_the_systems_trust_store(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Python's own default context can have no CA certificates at all (a Homebrew Python on
    macOS, for one), and then every wss:// connection fails to verify."""
    seen: list[object] = []

    async def fake_connect(url: str, **kw: object) -> object:
        seen.append(kw.get("ssl"))
        raise OSError("not really connecting")

    monkeypatch.setattr(sockets, "ws_connect", fake_connect)
    for url in ("wss://api.deepgram.com/v1/listen", "ws://127.0.0.1:9/v1/listen"):
        with pytest.raises(SocketError):
            asyncio.run(connect(url, {}))
    secure, plain = seen
    assert isinstance(secure, ssl.SSLContext) and type(secure).__module__.startswith("truststore")
    assert plain is None
