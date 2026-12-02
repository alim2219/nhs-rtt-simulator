"""The bank-holiday generator must agree with the GOV.UK feed wherever the feed exists."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from rtt_sim.pipeline.calendar import (
    build_calendar,
    easter_sunday,
    govuk_bank_holidays,
    rule_bank_holidays,
)

FEED = Path(__file__).parent / "fixtures" / "bank-holidays.json"


@pytest.mark.parametrize(
    ("year", "expected"),
    [
        (2016, date(2016, 3, 27)),
        (2019, date(2019, 4, 21)),
        (2024, date(2024, 3, 31)),
        (2026, date(2026, 4, 5)),
        (2030, date(2030, 4, 21)),
    ],
)
def test_easter(year: int, expected: date) -> None:
    assert easter_sunday(year) == expected


def test_rules_match_govuk_feed_for_every_year_it_covers() -> None:
    feed = govuk_bank_holidays(FEED)
    assert set(range(2021, 2030)) <= set(feed)
    for year in sorted(feed):
        assert rule_bank_holidays(year) == feed[year], year


def test_known_pre_2021_holidays() -> None:
    # VE Day 2020 replaced the early May holiday; Boxing Day 2015 fell on a Saturday.
    h2020 = rule_bank_holidays(2020)
    assert date(2020, 5, 8) in h2020 and date(2020, 5, 4) not in h2020
    assert date(2015, 12, 28) in rule_bank_holidays(2015)


def test_calendar_marks_sources_and_strikes() -> None:
    feed = govuk_bank_holidays(FEED)
    cal = build_calendar(date(2020, 12, 20), date(2021, 1, 5), feed, {date(2021, 1, 4)})
    by_day = cal.set_index("date")
    assert by_day.loc["2020-12-25", "bank_holiday_source"] == "rules"
    assert by_day.loc["2021-01-01", "bank_holiday_source"] == "gov.uk"
    assert by_day.loc["2021-01-04", "is_strike_day"]
    assert len(cal) == 17
