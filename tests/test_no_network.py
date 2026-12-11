"""The guard in conftest: nothing in the tests can reach past this machine."""

from __future__ import annotations

import socket

import pytest


def test_a_lookup_of_anywhere_else_fails() -> None:
    with pytest.raises(OSError, match="don't use the network"):
        socket.getaddrinfo("example.invalid", 443)


def test_a_connection_to_anywhere_else_fails() -> None:
    with socket.socket() as sock, pytest.raises(OSError, match="don't use the network"):
        sock.connect(("192.0.2.1", 443))  # a documentation address; never routed


def test_this_machine_is_still_allowed() -> None:
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen()
        with socket.socket() as client:
            client.connect(server.getsockname())
