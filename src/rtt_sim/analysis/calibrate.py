"""Calibrate the simulator to NHS England RTT data. Pure functions, no I/O.

What is estimated, and from what:

* **Day weights** (weekend and bank-holiday activity relative to a weekday) and
  **monthly patterns** for clock starts and for each kind of clock stop: a
  regression of log monthly volume on a continuous trend (a linear spline
  with annual knots, separately before and after COVID), month-of-year effects
  and log weighted working days (coefficient fixed at one), with the weights
  chosen by grid search. Easter moving between March and April, and
  months with 8 to 10 weekend days, identify the weights.
* **Strike effect**: the same regression includes rescheduled activity as a
  share of the month's volume, so its coefficient reads directly as "clock
  stops lost per appointment rescheduled because of a strike".
* **Severe winter**: the worst December-to-February shortfall against the usual
  pattern among non-COVID winters, from the regression residuals.
* **Status quo trend**: growth of the underlying (working-day and seasonally
  adjusted) daily rate over the last 36 months before the calibration end.
* **Priority curves**: clock stops by wait band divided by the average number
  waiting in that band, pooled over a recent window.
* **Unreported removals**: their shape across wait bands is fitted by replaying
  each month from the published starting distribution with the actual flows,
  and matching the next month's published distribution. Their level is the
  average intensity over the final year.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.optimize import least_squares

from rtt_sim.analysis.engine import EngineParams, simulate
from rtt_sim.analysis.timeline import DayWeights

Array = NDArray[np.float64]

SERIES = ("starts", "admitted", "nonadmitted")
FLOW_COLUMNS = {
    "starts": "clock_starts",
    "admitted": "completed_admitted",
    "nonadmitted": "completed_nonadmitted",
}
COVID_START, COVID_END = pd.Timestamp("2020-03-01"), pd.Timestamp("2022-03-01")
WEEKEND_GRID = np.round(np.arange(0.0, 0.61, 0.05), 2)
HOLIDAY_GRID = np.round(np.arange(0.0, 1.01, 0.05), 2)
#: Segments of the unreported-removal shape (weeks waited); the first is the reference.
REMOVAL_SEGMENTS = (0, 4, 13, 18, 26, 52)
#: Wait bands pooled when estimating priority curves, because few people wait that long.
TAIL_POOLS = ((60, 70), (70, 78), (78, 105))


@dataclass(frozen=True)
class SeriesFit:
    """Regression results for one monthly flow series."""

    weights: DayWeights
    month_effects: Array  # (12,) multipliers, Jan..Dec, mean 1
    strike_loss_per_rescheduled: float
    winter_shortfall: float  # severe winter, as a share of normal volume
    worst_winter: str
    trend_growth: float  # annual growth of the underlying daily rate
    level_per_day: float  # underlying daily rate (per unit weight) at the calibration end
    residual_sd: float  # sd of monthly log residuals around the trend
    r_squared: float


@dataclass(frozen=True)
class Calibration:
    """Everything the projection needs, estimated from data up to ``train_end``."""

    train_end: pd.Timestamp
    kernel_start: pd.Timestamp
    fits: dict[str, SeriesFit]
    priority_admitted: Array
    priority_nonadmitted: Array
    removal_shape: Array
    removal_level: float
    independent_share: dict[str, float]
    rescheduled_per_strike_day: float
    historic_admitted: Array  # priority curves from 2015-16, when the standard was met
    historic_nonadmitted: Array
    diagnostics: dict[str, float] = field(default_factory=dict)

    @property
    def n_bands(self) -> int:
        """Number of wait bands the curves cover."""
        return int(self.priority_admitted.shape[0])

    def engine_params(self, prioritisation: float = 0.0) -> EngineParams:
        """Parameters for projections (removals as a fixed intensity).

        Args:
            prioritisation: Blend from today's priority curves (0) to the 2015-16
                curves (1), when trusts aimed to treat patients before 18 weeks.
        """
        w = float(np.clip(prioritisation, 0.0, 1.0))
        return EngineParams(
            (1 - w) * self.priority_admitted + w * self.historic_admitted,
            (1 - w) * self.priority_nonadmitted + w * self.historic_nonadmitted,
            self.removal_level * self.removal_shape,
        )


# --------------------------------------------------------------------------- monthly data


def monthly_inputs(flows: pd.DataFrame, calendar: pd.DataFrame, end: pd.Timestamp) -> pd.DataFrame:
    """Monthly flows with strike intensity, from October 2015 to ``end``.

    Args:
        flows: National flows (with-estimates columns).
        calendar: Daily calendar with ``rescheduled``.
        end: Last month (inclusive).

    Returns:
        Frame indexed by month start with the three flow series, unreported
        removals, the waiting list and monthly rescheduled activity.
    """
    f = flows.set_index("month").sort_index()
    f = f.loc[f["clock_starts"].notna() & (f.index <= end)]
    out = pd.DataFrame({name: f[col] for name, col in FLOW_COLUMNS.items()})
    out["removals"] = f["unreported_removals"]
    out["waiting_list"] = f["waiting_list"]
    cal = calendar.set_index("date")
    resched = cal["rescheduled"].groupby(cal.index.to_period("M")).sum()
    out["rescheduled"] = resched.reindex(out.index.to_period("M")).fillna(0.0).to_numpy()
    return out


def weighted_days(calendar: pd.DataFrame, weights: DayWeights) -> pd.Series:
    """Sum of daily weights in each calendar month, indexed by month start."""
    w = weights.apply(calendar)
    out = w.groupby(w.index.to_period("M")).sum()
    out.index = out.index.to_timestamp()
    return out


def _in_window(index: pd.DatetimeIndex) -> np.ndarray:
    return ~((index >= COVID_START) & (index <= COVID_END))


def _financial_year(index: pd.DatetimeIndex) -> np.ndarray:
    return np.where(index.month >= 4, index.year, index.year - 1)


def _design(index: pd.DatetimeIndex, strike_share: Array) -> tuple[Array, list[str]]:
    """Design matrix: continuous trend per regime, month effects, strike intensity.

    The trend is a linear spline with a knot every April, fitted separately
    before and after the COVID gap. Unlike financial-year dummies, a continuous
    trend cannot absorb a repeating within-year pattern, so growth during a year
    is not mistaken for seasonality (and vice versa).
    """
    t = (index.year + (index.month - 1) / 12.0).to_numpy() - 2020.0
    cols, names = [], []
    for label, sel in (("pre", index < COVID_START), ("post", index > COVID_END)):
        ind = sel.astype(float)
        if ind.sum() == 0:
            continue
        cols += [ind, ind * t]
        names += [f"{label}_level", f"{label}_slope"]
        knots = index[sel & (index.month == 4)]
        for k in knots[1:]:
            tk = k.year + 3 / 12.0 - 2020.0
            cols.append(ind * np.maximum(t - tk, 0.0))
            names.append(f"{label}_hinge{k.year}")
    for m in range(1, 13):
        if m == 4:
            continue  # April is the reference month
        cols.append((index.month == m).astype(float))
        names.append(f"m{m}")
    cols.append(strike_share)
    names.append("strike")
    return np.column_stack(cols), names


def fit_series(
    monthly: pd.DataFrame, calendar: pd.DataFrame, name: str, trend_months: int = 36
) -> SeriesFit:
    """Fit day weights, monthly pattern, strike and winter effects and trend for one series.

    Args:
        monthly: Output of :func:`monthly_inputs`.
        calendar: Daily calendar.
        name: One of :data:`SERIES`.
        trend_months: Window for the status quo trend, ending at the last month.

    Returns:
        A :class:`SeriesFit`.
    """
    data = monthly.loc[_in_window(monthly.index)]
    y = np.log(data[name].to_numpy())
    level = data[name].rolling(12, center=True, min_periods=6).mean().to_numpy()
    strike_share = data["rescheduled"].to_numpy() / level
    x, names = _design(data.index, strike_share)

    best: tuple[float, float, float, Array] | None = None
    for we in WEEKEND_GRID:
        for bh in HOLIDAY_GRID:
            omega = weighted_days(calendar, DayWeights(we, bh)).reindex(data.index).to_numpy()
            target = y - np.log(omega)
            coef, *_ = np.linalg.lstsq(x, target, rcond=None)
            ssr = float(np.sum((target - x @ coef) ** 2))
            if best is None or ssr < best[0]:
                best = (ssr, we, bh, coef)
    assert best is not None
    ssr, we, bh, coef = best
    weights = DayWeights(float(we), float(bh))
    omega_all = weighted_days(calendar, weights)
    target = y - np.log(omega_all.reindex(data.index).to_numpy())
    resid = target - x @ coef
    r2 = 1 - ssr / float(np.sum((target - target.mean()) ** 2))

    effects = np.ones(12)
    for m in range(1, 13):
        if m != 4:
            effects[m - 1] = np.exp(coef[names.index(f"m{m}")])
    effects = effects / effects.mean()
    beta = float(-coef[names.index("strike")])

    # Severe winter: worst mean residual over December to February.
    winters = {}
    res = pd.Series(resid, index=data.index)
    for fy in np.unique(_financial_year(data.index)):
        sel = res[(_financial_year(res.index) == fy) & res.index.month.isin([12, 1, 2])]
        if len(sel) == 3:
            winters[f"{fy}/{(fy + 1) % 100:02d}"] = float(sel.mean())
    worst = min(winters, key=winters.get)
    shortfall = float(max(0.0, 1 - np.exp(winters[worst])))

    # Status quo trend on the underlying daily rate.
    full = monthly.copy()
    omega_full = omega_all.reindex(full.index).to_numpy()
    month_mult = effects[full.index.month - 1]
    lvl = full[name].rolling(12, center=True, min_periods=6).mean().to_numpy()
    strike_mult = 1 - beta * full["rescheduled"].to_numpy() / lvl
    underlying = full[name].to_numpy() / (omega_full * month_mult * strike_mult)
    recent = np.log(underlying[-trend_months:])
    t = np.arange(len(recent)) / 12.0
    slope, intercept = np.polyfit(t, recent, 1)
    fitted = intercept + slope * t
    return SeriesFit(
        weights=weights,
        month_effects=effects,
        strike_loss_per_rescheduled=beta,
        winter_shortfall=shortfall,
        worst_winter=worst,
        trend_growth=float(np.exp(slope) - 1),
        level_per_day=float(np.exp(fitted[-1])),
        residual_sd=float(np.std(recent - fitted, ddof=2)),
        r_squared=float(r2),
    )


# --------------------------------------------------------------------------- distributions


def band_matrix(bands: pd.DataFrame, part: str, months: pd.DatetimeIndex, k: int) -> Array:
    """``(len(months), k)`` counts by band for one part (top band is open)."""
    sub = bands[(bands["part"] == part) & bands["month"].isin(months)]
    wide = sub.pivot_table(index="month", columns="band", values="count", aggfunc="sum")
    wide = wide.reindex(months)
    if wide.isna().all(axis=1).any():
        missing = wide.index[wide.isna().all(axis=1)]
        raise KeyError(f"No {part} bands for {list(missing)[:3]}")
    if wide.shape[1] != k:
        raise ValueError(f"{part}: expected {k} bands, found {wide.shape[1]}")
    return wide.fillna(0.0).to_numpy()


def scaled_distributions(
    bands: pd.DataFrame, monthly: pd.DataFrame, months: pd.DatetimeIndex, k: int
) -> dict[str, Array]:
    """Band distributions rescaled to the published "with estimates" totals.

    The extracts cover only trusts that submitted; the headline series adds
    estimates for missing trusts. Shapes come from the extracts, levels from
    the headline.
    """
    out = {}
    for part, col in (
        ("incomplete", "waiting_list"),
        ("completed_admitted", "admitted"),
        ("completed_nonadmitted", "nonadmitted"),
    ):
        m = band_matrix(bands, part, months, k)
        out[part] = m * (monthly.loc[months, col].to_numpy() / m.sum(axis=1))[:, None]
    return out


def priority_curve(completed: Array, incomplete_prev: Array, incomplete_now: Array) -> Array:
    """Relative clock-stop intensity by band, pooled over months.

    Args:
        completed: ``(M, K)`` clock stops in each month by band at the stop.
        incomplete_prev: ``(M, K)`` waiting list by band at the start of each month.
        incomplete_now: ``(M, K)`` waiting list by band at the end of each month.

    Returns:
        ``(K,)`` curve scaled so the list-weighted average is 1.
    """
    exposure = 0.5 * (incomplete_prev + incomplete_now)
    num, den = completed.sum(axis=0), exposure.sum(axis=0)
    k = num.shape[0]
    for lo, hi in TAIL_POOLS:
        lo, hi = min(lo, k - 1), min(hi, k)
        if hi > lo:
            num[lo:hi] = num[lo:hi].sum()
            den[lo:hi] = den[lo:hi].sum()
    curve = np.where(den > 0, num / np.maximum(den, 1e-9), 0.0)
    return curve / (np.sum(curve * den) / np.sum(den))


def removal_shape(log_multipliers: Array, k: int) -> Array:
    """Piecewise-constant shape over :data:`REMOVAL_SEGMENTS` (first segment = 1)."""
    shape = np.ones(k)
    for lo, u in zip(REMOVAL_SEGMENTS[1:], log_multipliers, strict=True):
        shape[min(lo, k) :] = np.exp(u)
    return shape


# --------------------------------------------------------------------------- one-month replays


@dataclass(frozen=True)
class ReplayBatch:
    """Inputs to replay many single months at once, each from its own starting state."""

    initial: Array  # (M, K)
    observed_end: Array  # (M, K)
    starts: Array  # (M, W)
    admitted: Array  # (M, W)
    nonadmitted: Array  # (M, W)
    removals: Array  # (M, W)
    tick_lo: np.ndarray  # (M,) last tick at or before the month end
    tick_frac: Array  # (M,) working-day fraction of the following week elapsed


def _daily_profile(monthly: pd.Series, weights: pd.Series, days: pd.DatetimeIndex) -> Array:
    month_weight = weights.groupby(weights.index.to_period("M")).sum()
    per = days.to_period("M")
    values = monthly.copy()
    values.index = values.index.to_period("M")
    v = values.reindex(per).ffill().bfill().to_numpy()
    return weights.reindex(days).to_numpy() * v / month_weight.reindex(per).to_numpy()


def build_replays(
    monthly: pd.DataFrame,
    dists: dict[str, Array],
    months: pd.DatetimeIndex,
    calendar: pd.DataFrame,
    fits: dict[str, SeriesFit],
    weeks: int = 5,
) -> ReplayBatch:
    """Set up one-month replays for each month after the first in ``months``.

    Args:
        monthly: Output of :func:`monthly_inputs`.
        dists: Output of :func:`scaled_distributions` over ``months``.
        months: Consecutive month starts.
        calendar: Daily calendar.
        fits: Series fits (for day weights).
        weeks: Weeks simulated per replay (must pass the month end).

    Returns:
        A :class:`ReplayBatch` for months ``months[1:]``.
    """
    w = {s: fits[s].weights.apply(calendar) for s in SERIES}
    w_removal = w["nonadmitted"]
    inc = dists["incomplete"]
    rows = {key: [] for key in ("starts", "admitted", "nonadmitted", "removals")}
    lo, frac = [], []
    for i in range(1, len(months)):
        origin = months[i] - pd.Timedelta(days=1)  # last day of the previous month
        days = pd.date_range(origin + pd.Timedelta(days=1), periods=7 * weeks, freq="D")
        for key, series in (
            ("starts", "starts"),
            ("admitted", "admitted"),
            ("nonadmitted", "nonadmitted"),
        ):
            prof = _daily_profile(monthly[series], w[series], days)
            rows[key].append(prof.reshape(weeks, 7).sum(axis=1))
        prof = _daily_profile(monthly["removals"].clip(lower=0), w_removal, days)
        rows["removals"].append(prof.reshape(weeks, 7).sum(axis=1))
        month_end = months[i] + pd.offsets.MonthEnd(0)
        d = (month_end - origin).days
        tick, rem = divmod(d, 7)
        week = w["starts"].reindex(days[7 * tick : 7 * tick + 7]).to_numpy()
        lo.append(tick)
        frac.append(week[:rem].sum() / week.sum() if rem else 0.0)
    return ReplayBatch(
        initial=inc[:-1],
        observed_end=inc[1:],
        starts=np.array(rows["starts"]),
        admitted=np.array(rows["admitted"]),
        nonadmitted=np.array(rows["nonadmitted"]),
        removals=np.array(rows["removals"]),
        tick_lo=np.array(lo),
        tick_frac=np.array(frac),
    )


def replay(batch: ReplayBatch, params: EngineParams) -> tuple[Array, Array]:
    """Run every replay; return predicted month-end stocks and removal intensities."""
    run = simulate(
        batch.initial,
        batch.starts,
        batch.admitted,
        batch.nonadmitted,
        params,
        removal_targets=batch.removals,
    )
    idx = np.arange(len(batch.tick_lo))
    lo = run.stocks[idx, batch.tick_lo]
    hi = run.stocks[idx, np.minimum(batch.tick_lo + 1, run.stocks.shape[1] - 1)]
    pred = (1 - batch.tick_frac)[:, None] * lo + batch.tick_frac[:, None] * hi
    # Average removal intensity per person-week, to set the projection level.
    exposure = run.stocks[:, :-1].sum(axis=2)
    intensity = run.removals / np.maximum(exposure, 1.0)
    return pred, intensity


def fit_removal_shape(batch: ReplayBatch, s_a: Array, s_n: Array) -> tuple[Array, float, float]:
    """Fit the unreported-removal shape by matching next-month distributions.

    Returns:
        ``(shape, level, rmse_pp)``: the shape across bands, the mean weekly
        intensity scale over the final 12 replays, and the root-mean-square error
        of predicted band shares in percentage points.
    """
    k = s_a.shape[0]
    obs_share = batch.observed_end / batch.observed_end.sum(axis=1, keepdims=True)

    def residuals(u: Array) -> Array:
        params = EngineParams(s_a, s_n, removal_shape(u, k))
        pred, _ = replay(batch, params)
        share = pred / pred.sum(axis=1, keepdims=True)
        return 100 * (share - obs_share).ravel()

    n_free = len(REMOVAL_SEGMENTS) - 1
    sol = least_squares(residuals, np.zeros(n_free), bounds=(-3, 3), x_scale=0.5, max_nfev=60)
    shape = removal_shape(sol.x, k)
    pred, intensity = replay(batch, EngineParams(s_a, s_n, shape))
    # The engine's removal intensity is theta_U * shape; recover theta_U per person-week.
    share = pred / pred.sum(axis=1, keepdims=True)
    rmse = float(np.sqrt(np.mean((100 * (share - obs_share)) ** 2)))
    mean_shape = float(np.mean(shape))
    level = float(np.mean(intensity[-12:]) / mean_shape) if mean_shape > 0 else 0.0
    return shape, level, rmse


def calibrate_removal_level(batch: ReplayBatch, params_shape: EngineParams) -> float:
    """Scale for the removal intensity that reproduces observed removals in hazard mode.

    Finds ``c`` such that running the final 12 replays with a fixed intensity
    ``c * shape`` produces the same total removals as observed.
    """
    sel = slice(max(0, len(batch.tick_lo) - 12), None)
    target = batch.removals[sel].sum()

    def total(c: float) -> float:
        p = EngineParams(
            params_shape.priority_admitted,
            params_shape.priority_nonadmitted,
            c * params_shape.removal_rate,
        )
        run = simulate(
            batch.initial[sel], batch.starts[sel], batch.admitted[sel], batch.nonadmitted[sel], p
        )
        return float(run.removals.sum())

    lo, hi = 0.0, 1.0
    while total(hi) < target:
        hi *= 2
        if hi > 1e3:
            break
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if total(mid) < target else (lo, mid)
    return 0.5 * (lo + hi)


# --------------------------------------------------------------------------- top level

#: Months whose priority pattern represents the era when the 18-week standard was met.
HISTORIC_PRIORITY_WINDOW = (pd.Timestamp("2015-10-01"), pd.Timestamp("2016-03-01"))


def historic_priority_curves(
    bands: pd.DataFrame, monthly: pd.DataFrame, k: int
) -> tuple[Array, Array]:
    """Priority curves from October 2015 to March 2016, extended to ``k`` bands.

    Those months carry 53 bands (top band 52+); the 52+ value is used for every
    band from 52 up. The standard was last met in this period, under targets on
    completed pathways that pushed trusts to treat patients before 18 weeks.
    """
    start, end = HISTORIC_PRIORITY_WINDOW
    months = pd.date_range(start, end, freq="MS")
    d = scaled_distributions(bands, monthly, months, 53)
    inc = d["incomplete"]
    out = []
    for part in ("completed_admitted", "completed_nonadmitted"):
        c = priority_curve(d[part][1:], inc[:-1], inc[1:])
        out.append(np.concatenate([c[:52], np.full(max(k - 52, 0), c[52])])[:k])
    return out[0], out[1]


def independent_share(totals: pd.DataFrame, end: pd.Timestamp) -> dict[str, float]:
    """Independent sector share of each kind of clock stop over the 12 months to ``end``."""
    recent = totals[(totals["month"] > end - pd.DateOffset(months=12)) & (totals["month"] <= end)]
    out = {}
    for series, part in (
        ("admitted", "completed_admitted"),
        ("nonadmitted", "completed_nonadmitted"),
    ):
        sub = recent[recent["part"] == part]
        out[series] = float(
            sub.loc[sub["provider_type"] == "independent", "count"].sum() / sub["count"].sum()
        )
    return out


def rescheduled_per_strike_day(
    calendar: pd.DataFrame, since: pd.Timestamp, end: pd.Timestamp
) -> float:
    """Average rescheduled activity per national strike day in a recent window."""
    cal = calendar[(calendar["date"] >= since) & (calendar["date"] <= end)]
    days = cal[cal["is_strike_day"]]
    return float(days["rescheduled"].mean()) if len(days) else float("nan")


def calibrate(
    flows: pd.DataFrame,
    bands: pd.DataFrame,
    calendar: pd.DataFrame,
    totals: pd.DataFrame,
    train_end: pd.Timestamp,
    kernel_months: int = 3,
) -> Calibration:
    """Estimate every parameter from data up to ``train_end`` (a month start).

    Args:
        flows: National flows.
        bands: National wait bands.
        calendar: Daily calendar with strike intensity.
        totals: Extract totals by provider type.
        train_end: Last month used.
        kernel_months: Months used for priority curves and removal shape. Priorities
            drift over time (more capacity went to long waiters in 2025-26), and a
            3-month window predicted the following six months without bias in
            out-of-sample tests, where 12- and 18-month windows did not.

    Returns:
        A :class:`Calibration`.
    """
    monthly = monthly_inputs(flows, calendar, train_end)
    fits = {s: fit_series(monthly, calendar, s) for s in SERIES}

    months = pd.date_range(train_end - pd.DateOffset(months=kernel_months), train_end, freq="MS")
    k = int(bands.loc[bands["month"] == train_end, "band"].max()) + 1
    era = bands.groupby("month")["band"].max()
    months = months[(era.reindex(months) == k - 1).to_numpy()]
    dists = scaled_distributions(bands, monthly, months, k)
    inc = dists["incomplete"]
    s_a = priority_curve(dists["completed_admitted"][1:], inc[:-1], inc[1:])
    hist_a, hist_n = historic_priority_curves(bands, monthly, k)
    s_n = priority_curve(dists["completed_nonadmitted"][1:], inc[:-1], inc[1:])

    batch = build_replays(monthly, dists, months, calendar, fits)
    shape, _, rmse = fit_removal_shape(batch, s_a, s_n)
    # The level uses a full year, so one validation push (March 2026) cannot set it.
    year = pd.date_range(train_end - pd.DateOffset(months=12), train_end, freq="MS")
    year = year[(era.reindex(year) == k - 1).to_numpy()]
    year_batch = build_replays(
        monthly, scaled_distributions(bands, monthly, year, k), year, calendar, fits
    )
    level = calibrate_removal_level(year_batch, EngineParams(s_a, s_n, shape))

    return Calibration(
        train_end=train_end,
        kernel_start=months[0],
        fits=fits,
        priority_admitted=s_a,
        priority_nonadmitted=s_n,
        historic_admitted=hist_a,
        historic_nonadmitted=hist_n,
        removal_shape=shape,
        removal_level=level,
        independent_share=independent_share(totals, train_end),
        rescheduled_per_strike_day=rescheduled_per_strike_day(
            calendar, pd.Timestamp("2025-01-01"), train_end + pd.offsets.MonthEnd(0)
        ),
        diagnostics={"replay_rmse_pp": rmse, "replay_months": float(len(batch.tick_lo))},
    )


# --------------------------------------------------------------------------- serialisation


def calibration_to_frame(cal: Calibration) -> pd.DataFrame:
    """Flatten a calibration to a long table (section, key, index, value, text)."""
    rows: list[dict[str, object]] = []

    def add(section: str, key: str, value: float, index: int = 0, text: str = "") -> None:
        rows.append(
            {"section": section, "key": key, "index": index, "value": float(value), "text": text}
        )

    add("meta", "train_end", 0, text=cal.train_end.date().isoformat())
    add("meta", "kernel_start", 0, text=cal.kernel_start.date().isoformat())
    for name, f in cal.fits.items():
        sec = f"fit.{name}"
        add(sec, "weekend", f.weights.weekend)
        add(sec, "bank_holiday", f.weights.bank_holiday)
        add(sec, "strike_loss_per_rescheduled", f.strike_loss_per_rescheduled)
        add(sec, "winter_shortfall", f.winter_shortfall, text=f.worst_winter)
        add(sec, "trend_growth", f.trend_growth)
        add(sec, "level_per_day", f.level_per_day)
        add(sec, "residual_sd", f.residual_sd)
        add(sec, "r_squared", f.r_squared)
        for i, v in enumerate(f.month_effects):
            add(sec, "month_effect", v, index=i)
    for key in (
        "priority_admitted",
        "priority_nonadmitted",
        "removal_shape",
        "historic_admitted",
        "historic_nonadmitted",
    ):
        for i, v in enumerate(getattr(cal, key)):
            add("curves", key, v, index=i)
    add("scalars", "removal_level", cal.removal_level)
    add("scalars", "rescheduled_per_strike_day", cal.rescheduled_per_strike_day)
    for k, v in cal.independent_share.items():
        add("independent_share", k, v)
    for k, v in cal.diagnostics.items():
        add("diagnostics", k, v)
    return pd.DataFrame(rows)


def calibration_from_frame(df: pd.DataFrame) -> Calibration:
    """Rebuild a calibration from :func:`calibration_to_frame` output."""

    def get(section: str, key: str) -> pd.DataFrame:
        sub = df[(df["section"] == section) & (df["key"] == key)].sort_values("index")
        if sub.empty:
            raise KeyError(f"Calibration missing {section}.{key}")
        return sub

    fits = {}
    for name in SERIES:
        sec = f"fit.{name}"
        winter = get(sec, "winter_shortfall").iloc[0]
        fits[name] = SeriesFit(
            weights=DayWeights(
                get(sec, "weekend")["value"].iloc[0], get(sec, "bank_holiday")["value"].iloc[0]
            ),
            month_effects=get(sec, "month_effect")["value"].to_numpy(),
            strike_loss_per_rescheduled=get(sec, "strike_loss_per_rescheduled")["value"].iloc[0],
            winter_shortfall=winter["value"],
            worst_winter=winter["text"],
            trend_growth=get(sec, "trend_growth")["value"].iloc[0],
            level_per_day=get(sec, "level_per_day")["value"].iloc[0],
            residual_sd=get(sec, "residual_sd")["value"].iloc[0],
            r_squared=get(sec, "r_squared")["value"].iloc[0],
        )
    diag = df[df["section"] == "diagnostics"]
    share = df[df["section"] == "independent_share"]
    return Calibration(
        train_end=pd.Timestamp(get("meta", "train_end")["text"].iloc[0]),
        kernel_start=pd.Timestamp(get("meta", "kernel_start")["text"].iloc[0]),
        fits=fits,
        priority_admitted=get("curves", "priority_admitted")["value"].to_numpy(),
        priority_nonadmitted=get("curves", "priority_nonadmitted")["value"].to_numpy(),
        historic_admitted=get("curves", "historic_admitted")["value"].to_numpy(),
        historic_nonadmitted=get("curves", "historic_nonadmitted")["value"].to_numpy(),
        removal_shape=get("curves", "removal_shape")["value"].to_numpy(),
        removal_level=float(get("scalars", "removal_level")["value"].iloc[0]),
        independent_share=dict(zip(share["key"], share["value"].astype(float), strict=True)),
        rescheduled_per_strike_day=float(
            get("scalars", "rescheduled_per_strike_day")["value"].iloc[0]
        ),
        diagnostics=dict(zip(diag["key"], diag["value"].astype(float), strict=True)),
    )
