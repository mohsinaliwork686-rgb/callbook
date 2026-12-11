from __future__ import annotations

import ipaddress
import socket
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from callbook.business import Business, load_business
from callbook.clock import FixedClock

LONDON = ZoneInfo("Europe/London")


def london(year: int, month: int, day: int, hour: int = 0, minute: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=LONDON)


# Tuesday 8 December 2026, 10:10 in Ashworth: the shop is open.
NOW = london(2026, 12, 8, 10, 10)


def _on_this_machine(host: object) -> bool:
    if host is None or host == "localhost":
        return True
    try:
        return ipaddress.ip_address(str(host).split("%")[0]).is_loopback
    except ValueError:
        return False


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """No test reaches past this machine: a lookup or connection to anywhere else fails at once,
    so a fake that's missing shows up as an error instead of a request to a real provider."""
    real_lookup = socket.getaddrinfo
    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex

    def lookup(host: object, *args: object, **kwargs: object) -> object:
        if not _on_this_machine(host):
            raise OSError(f"tests don't use the network (looked up {host})")
        return real_lookup(host, *args, **kwargs)  # type: ignore[arg-type]

    def refuse(address: object) -> None:
        if isinstance(address, tuple) and not _on_this_machine(address[0]):
            raise OSError(f"tests don't use the network (connected to {address[0]})")

    def connect(self: socket.socket, address: object) -> None:
        refuse(address)
        real_connect(self, address)  # type: ignore[arg-type]

    def connect_ex(self: socket.socket, address: object) -> int:
        refuse(address)
        return real_connect_ex(self, address)  # type: ignore[arg-type]

    monkeypatch.setattr(socket, "getaddrinfo", lookup)
    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", connect_ex)
    yield


@pytest.fixture
def business() -> Business:
    return load_business()


@pytest.fixture
def clock() -> FixedClock:
    return FixedClock(NOW)


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "callbook.db"
