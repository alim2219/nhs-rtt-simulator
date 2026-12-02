"""Turn levers into monthly flows, run the engine, and summarise the results.

Status quo: each flow continues on its own recent trend (from calibration), with
the usual monthly pattern and working-day calendar. The levers then move flows
away from that path:

* referral growth replaces the clock-start trend;
* capacity and productivity growth multiply both kinds of clock stop, relative to
  the status quo combination (so the defaults reproduce the trend exactly);
* independent sector activity scales the independent share of clock stops;
* strike days remove clock stops at the calibrated rate per rescheduled appointment;
* a severe winter removes the calibrated shortfall every December to February;
* prioritisation blends today's priority curves towards the 2015-16 curves, when
  trusts aimed to treat patients before they passed 18 weeks.

Pure functions, no I/O.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from rtt_sim.analysis.calibrate import Calibration, weighted_days
from rtt_sim.analysis.engine import EngineParams, simulate
from rtt_sim.analysis.timeline import (
    Timeline,
    month_end_stocks,
    monthly_to_daily,
    percentile_wait,
    weekly_to_monthly,
)

Array = NDArray[np.float64]
STRIKE_ROUND_DAYS = 5

#: Levers set in percent in the app and config, and as fractions in the model.
PERCENT_LEVERS = frozenset(
    {
        "referral_growth",
        "capacity_growth",
        "productivity_growth",
        "independent_sector_change",
        "prioritisation",
    }
)


@dataclass(frozen=True)
class Levers:
    """Policy levers. Growth rates are annual fractions (0.02 = 2% a year)."""

    referral_growth: float
    capacity_growth: float
    productivity_growth: float
    independent_sector_change: float = 0.0  # 0.5 = 50% more independent sector activity
    strike_days_per_year: float = 0.0
    severe_winter: bool = False
    prioritisation: float = 0.0  # 0 = today's priorities, 1 = the 2015-16 pattern

    def with_(self, **changes: object) -> Levers:
        """Copy with some levers changed."""
        return replace(self, **changes)


@dataclass(frozen=True)
class Context:
    """Fixed inputs to every projection: calibration, calendar and starting state."""

    calibration: Calibration
    calendar: pd.DataFrame
    initial: Array  # (K,) waiting list by band at the origin
    origin: pd.Timestamp  # last day of the calibration end month
    horizon_end: pd.Timestamp
    productivity_status_quo: float
    strike_loss_per_rescheduled: float

    def total_stop_trend(self) -> float:
        """Volume-weighted status quo growth of all clock stops."""
        f = self.calibration.fits
        wa, wn = f["admitted"].level_per_day, f["nonadmitted"].level_per_day
        return (wa * f["admitted"].trend_growth + wn * f["nonadmitted"].trend_growth) / (wa + wn)

    def status_quo(self) -> Levers:
        """Levers that reproduce the recent trends."""
        total = self.total_stop_trend()
        p = self.productivity_status_quo
        return Levers(
            referral_growth=self.calibration.fits["starts"].trend_growth,
            capacity_growth=(1 + total) / (1 + p) - 1,
            productivity_growth=p,
        )


def projection_months(ctx: Context) -> pd.DatetimeIndex:
    """Month starts from the month after the origin to the horizon (plus one spare)."""
    first = (ctx.origin + pd.Timedelta(days=1)).normalize()
    return pd.date_range(first, ctx.horizon_end + pd.offsets.MonthBegin(1), freq="MS")


def strike_schedule(months: pd.DatetimeIndex, days_per_year: float, per_day: float) -> pd.Series:
    """Rescheduled activity per month from a strike-days lever.

    Strikes come in rounds of up to five days, spread evenly through each year
    of the projection, starting in its second month.

    Args:
        months: Projection month starts.
        days_per_year: Strike days a year (the lever).
        per_day: Rescheduled activity per strike day (calibrated, recent rounds).

    Returns:
        Rescheduled activity per month.
    """
    out = pd.Series(0.0, index=months)
    if days_per_year <= 0 or not np.isfinite(per_day):
        return out
    rounds = int(np.ceil(days_per_year / STRIKE_ROUND_DAYS))
    spacing = 12 / rounds
    for year_start in range(0, len(months), 12):
        remaining = days_per_year
        for r in range(rounds):
            i = year_start + 1 + round(r * spacing)
            if i < len(months):
                d = min(STRIKE_ROUND_DAYS, remaining)
                out.iloc[i] += d * per_day
                remaining -= d
    return out


def monthly_drivers(
    ctx: Context, levers: Levers, rescheduled: pd.Series | None = None
) -> pd.DataFrame:
    """Monthly clock starts and clock-stop capacity for a scenario.

    Args:
        ctx: Projection context.
        levers: Scenario levers.
        rescheduled: Strike rescheduling by month; if omitted it is generated
            from ``levers.strike_days_per_year``.

    Returns:
        Frame indexed by month start with ``starts``, ``admitted``, ``nonadmitted``
        and ``rescheduled``.
    """
    cal = ctx.calibration
    months = projection_months(ctx)
    t = ((months.year - ctx.origin.year) * 12 + months.month - ctx.origin.month) / 12.0
    sq = ctx.status_quo()
    shift = ((1 + levers.capacity_growth) * (1 + levers.productivity_growth)) / (
        (1 + sq.capacity_growth) * (1 + sq.productivity_growth)
    )
    if rescheduled is None:
        rescheduled = strike_schedule(
            months, levers.strike_days_per_year, cal.rescheduled_per_strike_day
        )
    rescheduled = rescheduled.reindex(months).fillna(0.0)
    winter = levers.severe_winter & months.month.isin([12, 1, 2])

    out = pd.DataFrame(index=months)
    out["rescheduled"] = rescheduled.to_numpy()
    for series in ("starts", "admitted", "nonadmitted"):
        fit = cal.fits[series]
        omega = weighted_days(ctx.calendar, fit.weights).reindex(months).to_numpy()
        base = fit.level_per_day * omega * fit.month_effects[months.month - 1]
        if series == "starts":
            out[series] = base * (1 + levers.referral_growth) ** t
            continue
        vol = base * (1 + fit.trend_growth) ** t * shift**t
        vol *= 1 + cal.independent_share[series] * levers.independent_sector_change
        vol *= np.where(winter, 1 - fit.winter_shortfall, 1.0)
        out[series] = vol
    stops = out["admitted"] + out["nonadmitted"]
    lost = out["rescheduled"] * ctx.strike_loss_per_rescheduled
    for series in ("admitted", "nonadmitted"):
        out[series] = np.maximum(out[series] - lost * out[series] / stops, 0.0)
    return out


@dataclass(frozen=True)
class Projection:
    """Monthly outputs of one or more scenarios (batch along the first axis)."""

    month_ends: pd.DatetimeIndex
    waiting_list: Array  # (B, M)
    within_18w_share: Array
    over_52w: Array
    median_wait: Array
    p92_wait: Array
    starts: Array
    admitted: Array
    nonadmitted: Array
    removals: Array
    capacity_shortfall: Array

    def frame(self, b: int = 0) -> pd.DataFrame:
        """One scenario as a tidy monthly table."""
        return pd.DataFrame(
            {
                "waiting_list": self.waiting_list[b],
                "within_18w_share": self.within_18w_share[b],
                "over_52w": self.over_52w[b],
                "median_wait": self.median_wait[b],
                "p92_wait": self.p92_wait[b],
                "starts": self.starts[b],
                "admitted": self.admitted[b],
                "nonadmitted": self.nonadmitted[b],
                "removals": self.removals[b],
                "capacity_shortfall": self.capacity_shortfall[b],
            },
            index=pd.Index(self.month_ends, name="month_end"),
        )


def run_drivers(
    ctx: Context,
    drivers: list[pd.DataFrame],
    removal_targets: list[pd.Series] | None = None,
    prioritisation: float = 0.0,
    params: EngineParams | None = None,
) -> Projection:
    """Run the engine for a batch of monthly driver tables sharing one context.

    Args:
        ctx: Projection context.
        drivers: One frame per scenario (output of :func:`monthly_drivers`).
        removal_targets: Optional monthly unreported removals per scenario (replays).
        prioritisation: Priority blend shared by the whole batch.
        params: Engine parameters to use instead of the calibrated ones (uncertainty runs).

    Returns:
        A :class:`Projection` covering month ends from the origin's next month to
        the horizon.
    """
    cal = ctx.calibration
    n_weeks = Timeline.weeks_to_cover(ctx.origin, ctx.horizon_end) + 1
    timeline = Timeline(ctx.origin, n_weeks)
    weights = {s: cal.fits[s].weights.apply(ctx.calendar) for s in cal.fits}
    daily: dict[str, list[pd.Series]] = {s: [] for s in ("starts", "admitted", "nonadmitted")}
    for d in drivers:
        for s in daily:
            daily[s].append(monthly_to_daily(d[s], weights[s], timeline))
    weekly = {
        s: np.stack([x.to_numpy().reshape(n_weeks, 7).sum(1) for x in v]) for s, v in daily.items()
    }
    targets = None
    if removal_targets is not None:
        targets = np.stack(
            [
                monthly_to_daily(u, weights["nonadmitted"], timeline)
                .to_numpy()
                .reshape(n_weeks, 7)
                .sum(1)
                for u in removal_targets
            ]
        )
    run = simulate(
        np.tile(ctx.initial, (len(drivers), 1)),
        weekly["starts"],
        weekly["admitted"],
        weekly["nonadmitted"],
        params or cal.engine_params(prioritisation),
        removal_targets=targets,
    )

    ends, stocks = month_end_stocks(run.stocks, timeline, weights["starts"])
    keep = ends <= ctx.horizon_end
    ends, stocks = ends[keep], stocks[:, keep]
    total = stocks.sum(axis=2)

    def monthly(flow: Array, profile: list[pd.Series] | pd.Series) -> Array:
        rows = []
        for b in range(flow.shape[0]):
            prof = profile[b] if isinstance(profile, list) else profile
            rows.append(weekly_to_monthly(flow[b], prof, timeline)[0].reindex(ends).to_numpy())
        return np.array(rows)

    return Projection(
        month_ends=ends,
        waiting_list=total,
        within_18w_share=stocks[:, :, :18].sum(axis=2) / total,
        over_52w=stocks[:, :, 52:].sum(axis=2),
        median_wait=percentile_wait(stocks, 0.5),
        p92_wait=percentile_wait(stocks, 0.92),
        starts=monthly(run.starts, daily["starts"]),
        admitted=monthly(run.admitted, daily["admitted"]),
        nonadmitted=monthly(run.nonadmitted, daily["nonadmitted"]),
        removals=monthly(run.removals, weights["nonadmitted"]),
        capacity_shortfall=monthly(run.capacity_shortfall, weights["nonadmitted"]),
    )


def project(ctx: Context, levers: list[Levers]) -> Projection:
    """Project a batch of lever settings.

    Scenarios sharing a priority blend run as one vectorised batch; the results
    are put back in the order given.
    """
    groups: dict[float, list[int]] = {}
    for i, lv in enumerate(levers):
        groups.setdefault(lv.prioritisation, []).append(i)
    parts = {
        w: run_drivers(ctx, [monthly_drivers(ctx, levers[i]) for i in idx], prioritisation=w)
        for w, idx in groups.items()
    }
    if len(parts) == 1:
        return next(iter(parts.values()))
    order = np.empty(len(levers), dtype=int)
    stacked: dict[str, list[Array]] = {}
    pos = 0
    for w, idx in groups.items():
        for j, i in enumerate(idx):
            order[i] = pos + j
        pos += len(idx)
        for name in Projection.__dataclass_fields__:
            if name != "month_ends":
                stacked.setdefault(name, []).append(getattr(parts[w], name))
    first = next(iter(parts.values()))
    fields = {name: np.concatenate(v, axis=0)[order] for name, v in stacked.items()}
    return Projection(month_ends=first.month_ends, **fields)


def first_month_reaching(projection: Projection, share: float, b: int = 0) -> pd.Timestamp | None:
    """First month end at which the 18-week share reaches ``share``, if any."""
    hit = np.nonzero(projection.within_18w_share[b] >= share)[0]
    return projection.month_ends[hit[0]] if len(hit) else None


def share_at(projection: Projection, when: pd.Timestamp) -> Array:
    """18-week share at a given month end, for every scenario in the batch."""
    i = projection.month_ends.get_indexer([when])[0]
    if i < 0:
        raise KeyError(f"{when.date()} is not a projected month end")
    return projection.within_18w_share[:, i]


def strike_loss_from_estimate(
    calendar: pd.DataFrame, list_impact: float, start: pd.Timestamp, end: pd.Timestamp
) -> float:
    """Clock stops lost per rescheduled appointment, from a published list impact.

    Args:
        calendar: Daily calendar with ``rescheduled``.
        list_impact: Published addition to the waiting list over the period.
        start: First day of the period.
        end: Last day of the period.

    Returns:
        ``list_impact`` divided by rescheduled activity in the period.
    """
    sel = (calendar["date"] >= start) & (calendar["date"] <= end)
    return float(list_impact / calendar.loc[sel, "rescheduled"].sum())


def make_context(
    calibration: Calibration,
    calendar: pd.DataFrame,
    initial: Array,
    horizon_end: pd.Timestamp,
    productivity_status_quo: float,
    strike_loss_per_rescheduled: float,
) -> Context:
    """Build a projection context starting at the end of the calibration month."""
    origin = calibration.train_end + pd.offsets.MonthEnd(0)
    return Context(
        calibration,
        calendar,
        np.asarray(initial, dtype=float),
        origin,
        horizon_end,
        productivity_status_quo,
        strike_loss_per_rescheduled,
    )


def apply_settings(base: Levers, settings: dict) -> Levers:
    """Apply settings in display units (percent, days, toggles) on top of ``base``.

    Args:
        base: Starting levers (usually the status quo).
        settings: Lever name to value as shown in the app or config.

    Returns:
        New levers.
    """
    changes: dict = {}
    for key, value in settings.items():
        if key in PERCENT_LEVERS:
            changes[key] = float(value) / 100.0
        elif key == "severe_winter":
            changes[key] = bool(value)
        else:
            changes[key] = float(value)
    return base.with_(**changes)
