"""Daily working-day calendar for England: weekends, bank holidays and strike days.

Bank holidays come from the GOV.UK feed where it reaches (2021 to 2029). Outside
that range they are generated from the standard England and Wales rules plus a
short list of one-off changes. A test checks the generator against the feed for
every year the feed covers, so the two sources are known to agree.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from rtt_sim.pipeline.schemas import calendar_schema

GOVUK_URL = "https://www.gov.uk/bank-holidays.json"
DIVISION = "england-and-wales"

#: One-off changes to the standard rules: year -> (dates removed, dates added).
#: 2020: early May holiday moved to VE Day (8 May). 2022: spring holiday moved to
#: 2 June, plus the Platinum Jubilee (3 June) and the State Funeral (19 September).
#: 2023: the Coronation (8 May).
EXCEPTIONS: dict[int, tuple[set[date], set[date]]] = {
    2020: ({date(2020, 5, 4)}, {date(2020, 5, 8)}),
    2022: ({date(2022, 5, 30)}, {date(2022, 6, 2), date(2022, 6, 3), date(2022, 9, 19)}),
    2023: (set(), {date(2023, 5, 8)}),
}


def easter_sunday(year: int) -> date:
    """Gregorian Easter Sunday (anonymous Gregorian algorithm)."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    ell = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * ell) // 451
    month, day = divmod(h + ell - 7 * m + 114, 31)
    return date(year, month, day + 1)


def _first_monday(year: int, month: int) -> date:
    d = date(year, month, 1)
    return d + timedelta(days=(7 - d.weekday()) % 7)


def _last_monday(year: int, month: int) -> date:
    nxt = date(year + (month == 12), month % 12 + 1, 1)
    d = nxt - timedelta(days=1)
    return d - timedelta(days=d.weekday())


def rule_bank_holidays(year: int) -> set[date]:
    """England and Wales bank holidays for ``year`` from the standard rules and known exceptions."""
    holidays: set[date] = set()
    new_year = date(year, 1, 1)
    holidays.add(new_year + timedelta(days={5: 2, 6: 1}.get(new_year.weekday(), 0)))
    easter = easter_sunday(year)
    holidays |= {easter - timedelta(days=2), easter + timedelta(days=1)}
    holidays |= {_first_monday(year, 5), _last_monday(year, 5), _last_monday(year, 8)}
    # Christmas and Boxing Day, each moved to the next free weekday if it falls at a weekend.
    taken: set[date] = set()
    for d in (date(year, 12, 25), date(year, 12, 26)):
        day = d
        while day.weekday() >= 5 or day in taken:
            day += timedelta(days=1)
        taken.add(day)
    holidays |= taken
    removed, added = EXCEPTIONS.get(year, (set(), set()))
    return (holidays - removed) | added


def govuk_bank_holidays(feed_path: Path) -> dict[int, set[date]]:
    """Read the GOV.UK bank holiday feed, grouped by year."""
    data = json.loads(feed_path.read_text(encoding="utf-8"))
    out: dict[int, set[date]] = {}
    for event in data[DIVISION]["events"]:
        d = date.fromisoformat(event["date"])
        out.setdefault(d.year, set()).add(d)
    return out


def build_calendar(
    start: date,
    end: date,
    govuk: dict[int, set[date]],
    strike_days: Iterable[date],
    rescheduled: pd.Series | None = None,
) -> pd.DataFrame:
    """Build the daily calendar from ``start`` to ``end`` inclusive.

    Args:
        start: First day.
        end: Last day.
        govuk: GOV.UK bank holidays by year (years present are taken from the feed).
        strike_days: Calendar days on which national industrial action began at 07:00.
        rescheduled: Elective activity rescheduled because of strikes, by day.

    Returns:
        A frame matching :func:`calendar_schema`.
    """
    strikes = set(strike_days)
    rows = []
    day = start
    while day <= end:
        if day.year in govuk:
            is_bh, source = day in govuk[day.year], "gov.uk"
        else:
            is_bh, source = day in rule_bank_holidays(day.year), "rules"
        rows.append(
            {
                "date": pd.Timestamp(day),
                "is_weekend": day.weekday() >= 5,
                "is_bank_holiday": is_bh,
                "bank_holiday_source": source if is_bh else "none",
                "is_strike_day": day in strikes,
            }
        )
        day += timedelta(days=1)
    df = pd.DataFrame(rows)
    resched = rescheduled if rescheduled is not None else pd.Series(dtype=float)
    df["rescheduled"] = resched.reindex(pd.DatetimeIndex(df["date"])).fillna(0.0).to_numpy()
    return calendar_schema().validate(df)
