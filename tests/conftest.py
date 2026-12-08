from __future__ import annotations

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


@pytest.fixture
def business() -> Business:
    return load_business()


@pytest.fixture
def clock() -> FixedClock:
    return FixedClock(NOW)


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "callbook.db"
