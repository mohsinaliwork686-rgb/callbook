from __future__ import annotations

from datetime import date, time
from importlib import resources
from pathlib import Path

import pytest

from callbook.business import (
    Business,
    BusinessFileError,
    Refused,
    duration_text,
    format_day,
    load_business,
)
from tests.conftest import NOW, london


def refusal(fn: object, *args: object) -> str:
    with pytest.raises(Refused) as caught:
        fn(*args)  # type: ignore[operator]
    return caught.value.reason


# ---------------------------------------------------------------------------- the bundled notes


def test_the_bundled_business_loads(business: Business) -> None:
    assert business.name == "Quillbrook Cycles"
    assert business.rules.benches == 2
    assert len(business.services) == 8
    assert business.hours[6] is not None and business.hours[6].opens == time(10, 0)


def test_services_are_found_by_id_or_name_loosely(business: Business) -> None:
    assert business.service("basic-service") is business.service("Basic Service")
    assert business.service("ebike diagnostics") is business.service("E-bike diagnostics")
    assert business.service("FULLSERVICE") is not None


def test_an_unknown_service_is_not_matched(business: Business) -> None:
    assert business.service("tyre fitting") is None
    assert business.service("") is None


def test_the_notes_text_carries_hours_services_and_policies(business: Business) -> None:
    text = business.notes_text()
    assert "- Monday to Saturday: 09:00 to 18:00" in text
    assert "- Sunday: 10:00 to 16:00" in text
    assert "- Friday 25 December 2026 (Christmas Day)" in text
    assert "- Full service: 2 hours 30 minutes, £95." in text
    assert "We don't repair e-bike motors or batteries" in text
    assert "at least 60 minutes' notice" in text


# ---------------------------------------------------------------------------- start times


def test_a_weekday_offers_every_half_hour_that_finishes_by_closing(business: Business) -> None:
    basic = business.service("basic-service")
    assert basic is not None
    starts = business.candidate_starts(basic, date(2026, 12, 10), NOW)
    assert starts[0] == time(9, 0) and starts[-1] == time(17, 0)
    assert len(starts) == 17


def test_a_long_job_on_a_sunday_must_start_early_enough(business: Business) -> None:
    full = business.service("full-service")
    assert full is not None
    starts = business.candidate_starts(full, date(2026, 12, 13), NOW)
    assert starts[0] == time(10, 0) and starts[-1] == time(13, 30)


def test_today_starts_respect_the_notice(business: Business) -> None:
    gear = business.service("gear-tune")
    assert gear is not None
    starts = business.candidate_starts(gear, date(2026, 12, 8), NOW)  # now is 10:10
    assert starts[0] == time(11, 30)
    assert starts[-1] == time(17, 0)  # 45 minutes: 17:15 would fit but isn't on the grid


def test_closed_past_and_far_days_offer_nothing(business: Business) -> None:
    basic = business.service("basic-service")
    assert basic is not None
    assert business.candidate_starts(basic, date(2026, 12, 25), NOW) == []
    assert business.candidate_starts(basic, date(2026, 12, 7), NOW) == []
    assert business.candidate_starts(basic, date(2027, 1, 6), NOW) == []
    assert business.candidate_starts(basic, date(2027, 1, 5), NOW) != []


# ---------------------------------------------------------------------------- refusals


def test_a_past_date_is_refused_with_today(business: Business) -> None:
    reason = refusal(business.check_day, date(2026, 12, 7), NOW)
    assert reason == "That date has passed. Today is Tuesday 8 December 2026."


def test_a_date_beyond_the_horizon_is_refused_with_the_last_day(business: Business) -> None:
    reason = refusal(business.check_day, date(2027, 1, 6), NOW)
    assert reason == "Bookings can be made up to 28 days ahead, so up to Tuesday 5 January 2027."


def test_a_closed_day_is_refused_with_why(business: Business) -> None:
    reason = refusal(business.check_day, date(2026, 12, 25), NOW)
    assert reason == "The workshop is closed on Friday 25 December (Christmas Day)."


def test_today_tomorrow_and_the_last_day_pass(business: Business) -> None:
    for day in (date(2026, 12, 8), date(2026, 12, 9), date(2027, 1, 5)):
        business.check_day(day, NOW)


def test_a_start_off_the_grid_is_refused(business: Business) -> None:
    basic = business.service("basic-service")
    reason = refusal(business.check_start, basic, date(2026, 12, 10), time(10, 15), NOW)
    assert reason == "Appointments start on the hour or half hour."


def test_a_start_before_opening_is_refused(business: Business) -> None:
    basic = business.service("basic-service")
    reason = refusal(business.check_start, basic, date(2026, 12, 13), time(9, 30), NOW)
    assert reason == "On Sunday the workshop opens at 10:00."


def test_a_job_that_would_run_past_closing_gets_the_latest_start(business: Business) -> None:
    full = business.service("full-service")
    reason = refusal(business.check_start, full, date(2026, 12, 13), time(14, 0), NOW)
    assert reason == (
        "Full service takes 2 hours 30 minutes, so the latest start on Sunday is 13:30."
    )


def test_a_start_inside_the_notice_says_the_earliest(business: Business) -> None:
    basic = business.service("basic-service")
    reason = refusal(business.check_start, basic, date(2026, 12, 8), time(10, 30), NOW)
    assert reason == "Bookings need at least 60 minutes' notice. The earliest start today is 11:30."


def test_a_start_that_has_passed_is_refused(business: Business) -> None:
    basic = business.service("basic-service")
    reason = refusal(business.check_start, basic, date(2026, 12, 8), time(9, 0), NOW)
    assert reason == "That time has already passed."


def test_allowed_starts_are_not_refused(business: Business) -> None:
    basic, full = business.service("basic-service"), business.service("full-service")
    assert basic is not None and full is not None
    business.check_start(basic, date(2026, 12, 10), time(17, 0), NOW)
    business.check_start(full, date(2026, 12, 13), time(13, 30), NOW)
    business.check_start(basic, date(2026, 12, 8), time(11, 30), NOW)


# ---------------------------------------------------------------------------- open or not


def test_is_open_follows_hours_and_closures(business: Business) -> None:
    assert business.is_open(london(2026, 12, 8, 10, 0))
    assert not business.is_open(london(2026, 12, 8, 18, 0))
    assert not business.is_open(london(2026, 12, 8, 8, 59))
    assert not business.is_open(london(2026, 12, 25, 12, 0))
    assert business.is_open(london(2026, 12, 13, 15, 59))


def test_next_opening_skips_closed_days(business: Business) -> None:
    assert business.next_opening(london(2026, 12, 8, 18, 30)) == london(2026, 12, 9, 9, 0)
    assert business.next_opening(london(2026, 12, 24, 18, 30)) == london(2026, 12, 27, 10, 0)


# ---------------------------------------------------------------------------- words


def test_days_and_durations_read_naturally() -> None:
    assert format_day(date(2026, 12, 10)) == "Thursday 10 December"
    assert format_day(date(2027, 1, 5), year=True) == "Tuesday 5 January 2027"
    assert duration_text(45) == "45 minutes"
    assert duration_text(60) == "1 hour"
    assert duration_text(150) == "2 hours 30 minutes"


# ---------------------------------------------------------------------------- bad files


BUNDLED = resources.files("callbook").joinpath("data/quillbrook.toml").read_text("utf-8")


def load_changed(tmp_path: Path, old: str, new: str) -> Business:
    assert old in BUNDLED
    path = tmp_path / "business.toml"
    path.write_text(BUNDLED.replace(old, new, 1), encoding="utf-8")
    return load_business(path)


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('monday = "09:00-18:00"', 'monday = "nine to six"', "monday should look like"),
        ('monday = "09:00-18:00"', 'monday = "18:00-09:00"', "closes before it opens"),
        ("minutes = 30", "minutes = 20", "multiple of 15"),
        ('id = "gear-tune"', 'id = "puncture-repair"', "appears twice"),
        ('timezone = "Europe/London"', 'timezone = "Europe/Ashworth"', "unknown timezone"),
        ("benches = 2", "benches = 0", "'benches' must be a whole number of at least 1"),
        ('name = "Quillbrook Cycles"', 'name = ""', "missing 'name'"),
    ],
)
def test_a_bad_business_file_says_what_is_wrong(
    tmp_path: Path, old: str, new: str, message: str
) -> None:
    with pytest.raises(BusinessFileError, match=message):
        load_changed(tmp_path, old, new)


def test_an_unchanged_copy_loads(tmp_path: Path) -> None:
    assert load_changed(tmp_path, "benches = 2", "benches = 2").rules.benches == 2
