"""Map between monthly figures and the engine's weekly ticks, using a daily calendar.

Monthly flows (clock starts, capacity) are spread over the days of each month in
proportion to working-day weights, then summed into weeks. Outputs go the other
way: weekly flows are spread back over their days and summed into months, and
month-end stocks are interpolated between the two ticks either side.

Tick ``t`` is the end of day ``origin + 7t``; week ``t`` (``t >= 1``) covers the
seven days after tick ``t - 1``. Pure functions, no I/O.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

Array = NDArray[np.float64]


@dataclass(frozen=True)
class DayWeights:
    """Relative activity on each kind of day (weekday = 1)."""

    weekend: float
    bank_holiday: float

    def apply(self, calendar: pd.DataFrame) -> pd.Series:
        """Weight for each day of a calendar with ``date``, ``is_weekend``, ``is_bank_holiday``."""
        w = np.where(calendar["is_weekend"], self.weekend, 1.0)
        w = np.where(calendar["is_bank_holiday"] & ~calendar["is_weekend"], self.bank_holiday, w)
        return pd.Series(w, index=pd.DatetimeIndex(calendar["date"]), name="weight")


@dataclass(frozen=True)
class Timeline:
    """Weekly ticks from a month-end origin, with the calendar needed to convert flows."""

    origin: pd.Timestamp
    n_weeks: int

    @property
    def tick_dates(self) -> pd.DatetimeIndex:
        """Date at each tick (index 0 is the origin)."""
        return pd.DatetimeIndex(
            [self.origin + pd.Timedelta(days=7 * t) for t in range(self.n_weeks + 1)]
        )

    @property
    def days(self) -> pd.DatetimeIndex:
        """Every simulated day (the day after the origin to the last tick)."""
        return pd.date_range(self.origin + pd.Timedelta(days=1), periods=7 * self.n_weeks, freq="D")

    def month_ends(self) -> pd.DatetimeIndex:
        """Month ends inside the simulated period (excluding the origin)."""
        ends = pd.date_range(self.origin, self.tick_dates[-1], freq="ME")
        return ends[ends > self.origin]

    @staticmethod
    def weeks_to_cover(origin: pd.Timestamp, last_month_end: pd.Timestamp) -> int:
        """Smallest number of weeks whose last tick reaches ``last_month_end``."""
        return int(np.ceil((last_month_end - origin).days / 7))


def monthly_to_daily(monthly: pd.Series, weights: pd.Series, timeline: Timeline) -> pd.Series:
    """Spread monthly totals over the simulated days in proportion to daily weights.

    Args:
        monthly: Totals indexed by month (any timestamp within the month).
        weights: Daily weights covering every month touched by the timeline.
        timeline: The simulation timeline.

    Returns:
        Daily values for every simulated day.

    Raises:
        KeyError: If a simulated month has no monthly value or weights are missing.
    """
    days = timeline.days
    w = weights.reindex(days)
    if w.isna().any():
        raise KeyError("Daily weights do not cover the timeline")
    month_of_day = days.to_period("M")
    month_weight = weights.groupby(weights.index.to_period("M")).sum()
    values = monthly.copy()
    values.index = pd.DatetimeIndex(values.index).to_period("M")
    missing = set(month_of_day.unique()) - set(values.index)
    if missing:
        raise KeyError(f"No monthly value for {sorted(missing)[:3]}")
    daily = (
        w.to_numpy()
        * values.reindex(month_of_day).to_numpy()
        / month_weight.reindex(month_of_day).to_numpy()
    )
    return pd.Series(daily, index=days)


def monthly_to_weekly(monthly: pd.Series, weights: pd.Series, timeline: Timeline) -> Array:
    """Spread monthly totals over days by weight and sum into weeks.

    Returns:
        ``(n_weeks,)`` weekly totals. See :func:`monthly_to_daily` for arguments.
    """
    return (
        monthly_to_daily(monthly, weights, timeline).to_numpy().reshape(timeline.n_weeks, 7).sum(1)
    )


def weekly_to_monthly(weekly: Array, profile: pd.Series, timeline: Timeline) -> pd.DataFrame:
    """Spread weekly flows over their days and sum into calendar months.

    Within each week, a flow is split across days in proportion to ``profile``.
    Passing the daily input that produced the weekly flow (for example daily
    capacity for clock stops) makes the round trip exact.

    Args:
        weekly: ``(B, n_weeks)`` or ``(n_weeks,)`` weekly flows.
        profile: Daily values or weights covering the timeline.
        timeline: The simulation timeline.

    Returns:
        Frame indexed by month-end timestamps, one column per batch member. Months
        only partly covered by the timeline are dropped.
    """
    w2 = np.atleast_2d(np.asarray(weekly, dtype=float))
    days = timeline.days
    w = profile.reindex(days).to_numpy(dtype=float).reshape(timeline.n_weeks, 7)
    totals = w.sum(axis=1, keepdims=True)
    share = np.where(totals > 0, w / np.where(totals > 0, totals, 1.0), 1.0 / 7.0)
    daily = (w2[:, :, None] * share[None, :, :]).reshape(w2.shape[0], -1)
    # Sum days into calendar months with plain numpy (pandas groupby is slow here).
    code = (days.year * 12 + days.month - 1).to_numpy()
    months, inverse = np.unique(code, return_inverse=True)
    sums = np.zeros((w2.shape[0], len(months)))
    for b in range(w2.shape[0]):
        sums[b] = np.bincount(inverse, weights=daily[b], minlength=len(months))
    starts = pd.to_datetime({"year": months // 12, "month": months % 12 + 1, "day": 1})
    ends = pd.DatetimeIndex(starts + pd.offsets.MonthEnd(0))
    full = (pd.DatetimeIndex(starts) > timeline.origin) & (ends <= days[-1])
    return pd.DataFrame(sums[:, full].T, index=ends[full])


def month_end_stocks(
    stocks: Array, timeline: Timeline, weights: pd.Series | None = None
) -> tuple[pd.DatetimeIndex, Array]:
    """Interpolate the band distribution at each month end between neighbouring ticks.

    The interpolation runs in *working-day time*, not calendar time. Referrals
    arrive mostly on weekdays, so within each one-week band people are bunched on
    weekdays. By ``d`` days after a tick, the share of each band that has crossed
    into the next is the share of a week's activity that falls on those ``d``
    days, not ``d / 7``. In the daily reference test this halves the error in the
    18-week share at month ends (about 0.1 points against about 0.2 for calendar time).

    Args:
        stocks: ``(B, n_weeks + 1, K)`` stocks at each tick.
        timeline: The simulation timeline.
        weights: Daily activity weights; uniform (calendar time) if omitted.

    Returns:
        Month-end dates and ``(B, n_months, K)`` interpolated stocks.
    """
    ends = timeline.month_ends()
    days_after = np.array([(e - timeline.origin).days for e in ends])
    lo = days_after // 7
    rem = days_after - 7 * lo
    if weights is None:
        frac = rem / 7.0
    else:
        # Day i of the timeline is the (i % 7 + 1)th day after tick i // 7.
        w = weights.reindex(timeline.days).to_numpy(dtype=float).reshape(timeline.n_weeks, 7)
        cum = np.concatenate([np.zeros((timeline.n_weeks, 1)), np.cumsum(w, axis=1)], axis=1)
        week_of = np.minimum(lo, timeline.n_weeks - 1)
        frac = np.where(rem > 0, cum[week_of, rem] / cum[week_of, 7], 0.0)
    hi = np.minimum(lo + 1, stocks.shape[1] - 1)
    out = (1 - frac)[None, :, None] * stocks[:, lo, :] + frac[None, :, None] * stocks[:, hi, :]
    return ends, out


def percentile_wait(dist: Array, q: float) -> Array:
    """Wait (weeks) below which a share ``q`` of pathways fall, from band counts.

    Interpolates linearly within one-week bands, as NHS England does for its
    aggregate medians and percentiles. A result in the open top band returns its
    lower bound.

    Args:
        dist: ``(..., K)`` counts by band.
        q: Share between 0 and 1.

    Returns:
        ``(...)`` waits in weeks.
    """
    cum = np.cumsum(dist, axis=-1)
    total = cum[..., -1:]
    target = q * total
    idx = np.argmax(cum >= target, axis=-1)
    prev = np.take_along_axis(
        np.concatenate([np.zeros_like(total), cum[..., :-1]], axis=-1), idx[..., None], axis=-1
    )[..., 0]
    band = np.take_along_axis(dist, idx[..., None], axis=-1)[..., 0]
    k = dist.shape[-1]
    within = np.where(band > 0, (target[..., 0] - prev) / np.where(band > 0, band, 1.0), 0.0)
    return np.where(idx == k - 1, float(k - 1), idx + within)
