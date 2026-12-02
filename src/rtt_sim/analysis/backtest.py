"""Backtests: can the model be trusted? Pure functions, no I/O.

Two tests, each run from a forecast origin using only data up to that origin:

* **Mechanism (A):** feed the model the *actual* monthly clock starts, clock
  stops and unreported removals after the origin. List size then matches by
  construction, so what is tested is the waiting-time machinery: the 18-week
  share, waits over 52 weeks and the median wait.
* **Forecast (B):** project everything at status quo from the origin (with the
  strike calendar as it actually happened, since strikes are a scenario input,
  not something the model forecasts) and compare with what happened, alongside
  two naive forecasts: no change, and the last 12 months' straight-line trend.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from rtt_sim.analysis.calibrate import (
    Calibration,
    monthly_inputs,
    scaled_distributions,
)
from rtt_sim.analysis.scenario import Context, make_context, monthly_drivers, run_drivers


@dataclass(frozen=True)
class AcceptanceCriteria:
    """Pass marks agreed in PLAN.md (decision D8)."""

    mechanism_p18_mae_pp: float = 1.0
    mechanism_over52_rel: float = 0.15
    forecast_list_rel_12m: float = 0.03
    forecast_p18_pp_12m: float = 2.0


@dataclass(frozen=True)
class BacktestResult:
    """Monthly comparison table plus scores for one origin."""

    origin: pd.Timestamp
    table: pd.DataFrame  # indexed by month end
    scores: dict[str, float]
    passed: dict[str, bool]


def _actual(flows: pd.DataFrame, months: pd.DatetimeIndex) -> pd.DataFrame:
    f = flows.set_index("month").reindex(months)
    out = f[["waiting_list", "within_18w_share", "over_52w", "median_wait_weeks"]].copy()
    out.index = months + pd.offsets.MonthEnd(0)
    return out


def _context(
    cal: Calibration,
    flows: pd.DataFrame,
    bands: pd.DataFrame,
    calendar: pd.DataFrame,
    horizon_end: pd.Timestamp,
    productivity: float,
    strike_loss: float,
) -> Context:
    monthly = monthly_inputs(flows, calendar, cal.train_end)
    k = cal.n_bands
    initial = scaled_distributions(bands, monthly, pd.DatetimeIndex([cal.train_end]), k)
    return make_context(
        cal, calendar, initial["incomplete"][0], horizon_end, productivity, strike_loss
    )


def naive_forecasts(
    flows: pd.DataFrame, origin: pd.Timestamp, months: pd.DatetimeIndex, column: str
) -> pd.DataFrame:
    """No-change and 12-month linear-trend forecasts of one column."""
    hist = flows.set_index("month")[column].loc[:origin].iloc[-12:]
    t_hist = np.arange(len(hist))
    slope, intercept = np.polyfit(t_hist, hist.to_numpy(), 1)
    ahead = np.arange(len(hist), len(hist) + len(months))
    return pd.DataFrame(
        {"no_change": hist.iloc[-1], "trend": intercept + slope * ahead},
        index=months + pd.offsets.MonthEnd(0),
    )


def run_backtest(
    cal: Calibration,
    flows: pd.DataFrame,
    bands: pd.DataFrame,
    calendar: pd.DataFrame,
    months_ahead: int,
    productivity: float,
    strike_loss: float,
    criteria: AcceptanceCriteria | None = None,
) -> BacktestResult:
    """Run both backtests from the calibration's end month.

    Args:
        cal: Calibration using data up to the origin only.
        flows: National flows (the full series; actuals after the origin are
            used only for the mechanism test's inputs and for scoring).
        bands: National wait bands.
        calendar: Daily calendar with strike intensity.
        months_ahead: Months to test.
        productivity: Status quo productivity growth.
        strike_loss: Clock stops lost per rescheduled appointment.
        criteria: Pass marks.

    Returns:
        A :class:`BacktestResult`.
    """
    criteria = criteria or AcceptanceCriteria()
    origin = cal.train_end
    months = pd.date_range(origin + pd.DateOffset(months=1), periods=months_ahead, freq="MS")
    horizon = months[-1] + pd.offsets.MonthEnd(0)
    ctx = _context(cal, flows, bands, calendar, horizon, productivity, strike_loss)
    full = monthly_inputs(flows, calendar, flows["month"].max())

    # A: mechanism, driven by actual flows.
    proj_months = pd.date_range(months[0], periods=months_ahead + 1, freq="MS")
    actual_flows = full.reindex(proj_months).ffill()
    drivers_a = actual_flows[["starts", "admitted", "nonadmitted"]].copy()
    mech = run_drivers(ctx, [drivers_a], removal_targets=[actual_flows["removals"].clip(lower=0)])

    # B: forecast at status quo, with the strike calendar as it happened.
    cal_daily = calendar.set_index("date")["rescheduled"]
    resched = cal_daily.groupby(cal_daily.index.to_period("M")).sum()
    resched.index = resched.index.to_timestamp()
    drivers_b = monthly_drivers(ctx, ctx.status_quo(), rescheduled=resched)
    fc = run_drivers(ctx, [drivers_b])

    actual = _actual(flows, months)
    ends = actual.index
    table = pd.DataFrame(index=ends)
    table["actual_list"] = actual["waiting_list"]
    table["actual_p18"] = actual["within_18w_share"]
    table["actual_over52"] = actual["over_52w"]
    table["actual_median"] = actual["median_wait_weeks"]
    m = mech.frame().reindex(ends)
    f = fc.frame().reindex(ends)
    table["mechanism_p18"] = m["within_18w_share"]
    table["mechanism_over52"] = m["over_52w"]
    table["mechanism_median"] = m["median_wait"]
    table["mechanism_list"] = m["waiting_list"]
    table["forecast_list"] = f["waiting_list"]
    table["forecast_p18"] = f["within_18w_share"]
    for col, name in (("waiting_list", "list"), ("within_18w_share", "p18")):
        naive = naive_forecasts(flows, origin, months, col)
        table[f"no_change_{name}"] = naive["no_change"]
        table[f"trend_{name}"] = naive["trend"]

    def mae_pp(col: str) -> float:
        return float(100 * (table[col] - table["actual_p18"]).abs().mean())

    last = table.iloc[min(11, len(table) - 1)]
    scores = {
        "mechanism_p18_mae_pp": mae_pp("mechanism_p18"),
        "mechanism_over52_rel": float(
            (
                (table["mechanism_over52"] - table["actual_over52"]).abs() / table["actual_over52"]
            ).mean()
        ),
        "mechanism_median_mae_weeks": float(
            (table["mechanism_median"] - table["actual_median"]).abs().mean()
        ),
        "forecast_list_rel_12m": float(abs(last["forecast_list"] / last["actual_list"] - 1)),
        "forecast_p18_pp_12m": float(100 * abs(last["forecast_p18"] - last["actual_p18"])),
        "forecast_p18_mae_pp": mae_pp("forecast_p18"),
        "no_change_p18_mae_pp": mae_pp("no_change_p18"),
        "trend_p18_mae_pp": mae_pp("trend_p18"),
        "forecast_list_mape": float(
            (table["forecast_list"] / table["actual_list"] - 1).abs().mean()
        ),
        "no_change_list_mape": float(
            (table["no_change_list"] / table["actual_list"] - 1).abs().mean()
        ),
        "trend_list_mape": float((table["trend_list"] / table["actual_list"] - 1).abs().mean()),
    }
    passed = {
        "mechanism_p18": scores["mechanism_p18_mae_pp"] <= criteria.mechanism_p18_mae_pp,
        "mechanism_over52": scores["mechanism_over52_rel"] <= criteria.mechanism_over52_rel,
        "forecast_list_12m": scores["forecast_list_rel_12m"] <= criteria.forecast_list_rel_12m,
        "forecast_p18_12m": scores["forecast_p18_pp_12m"] <= criteria.forecast_p18_pp_12m,
        "forecast_beats_naive_p18": scores["forecast_p18_mae_pp"]
        < min(scores["no_change_p18_mae_pp"], scores["trend_p18_mae_pp"]),
    }
    return BacktestResult(origin, table, scores, passed)


def forecast_errors(
    flows: pd.DataFrame,
    bands: pd.DataFrame,
    calendar: pd.DataFrame,
    totals: pd.DataFrame,
    origins: list[pd.Timestamp],
    productivity: float,
    strike_loss: float,
    horizon: int = 12,
) -> pd.DataFrame:
    """Status quo forecast errors from many origins, 1 to ``horizon`` months ahead.

    Each origin is calibrated on data up to that month only. Strikes enter as
    they actually happened (they are scenario inputs, not forecasts).

    Returns:
        Rows with ``origin``, ``months_ahead``, ``list_error`` (forecast / actual - 1)
        and ``share_error`` (forecast - actual, as a fraction).
    """
    from rtt_sim.analysis.calibrate import calibrate

    last = flows["month"].max()
    cal_daily = calendar.set_index("date")["rescheduled"]
    resched = cal_daily.groupby(cal_daily.index.to_period("M")).sum()
    resched.index = resched.index.to_timestamp()
    actual = flows.set_index("month")
    rows = []
    for origin in origins:
        months = pd.date_range(origin + pd.DateOffset(months=1), periods=horizon, freq="MS")
        if months[-1] > last:
            continue
        cal = calibrate(flows, bands, calendar, totals, origin)
        ctx = _context(
            cal,
            flows,
            bands,
            calendar,
            months[-1] + pd.offsets.MonthEnd(0),
            productivity,
            strike_loss,
        )
        fc = run_drivers(ctx, [monthly_drivers(ctx, ctx.status_quo(), rescheduled=resched)])
        f = fc.frame()
        for h, m in enumerate(months, start=1):
            end = m + pd.offsets.MonthEnd(0)
            a = actual.loc[m]
            rows.append(
                {
                    "origin": origin,
                    "months_ahead": h,
                    "list_error": float(f.loc[end, "waiting_list"] / a["waiting_list"] - 1),
                    "share_error": float(f.loc[end, "within_18w_share"] - a["within_18w_share"]),
                }
            )
    return pd.DataFrame(rows)
