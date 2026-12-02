"""Monthly <-> weekly conversion, month-end interpolation and percentile maths."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rtt_sim.analysis.timeline import (
    DayWeights,
    Timeline,
    month_end_stocks,
    monthly_to_daily,
    monthly_to_weekly,
    percentile_wait,
    weekly_to_monthly,
)


def _weights(start: str, end: str) -> pd.Series:
    days = pd.date_range(start, end, freq="D")
    cal = pd.DataFrame(
        {
            "date": days,
            "is_weekend": days.day_of_week >= 5,
            "is_bank_holiday": days == pd.Timestamp("2026-12-25"),
        }
    )
    return DayWeights(weekend=0.2, bank_holiday=0.1).apply(cal)


def test_day_weights() -> None:
    w = _weights("2026-12-20", "2026-12-27")
    assert w["2026-12-21"] == 1.0  # Monday
    assert w["2026-12-20"] == 0.2  # Sunday
    assert w["2026-12-25"] == 0.1  # Christmas Day, a Friday


def test_monthly_totals_survive_the_round_trip() -> None:
    origin = pd.Timestamp("2026-09-30")
    timeline = Timeline(origin, Timeline.weeks_to_cover(origin, pd.Timestamp("2027-06-30")))
    weights = _weights("2026-09-01", "2027-08-31")
    months = pd.period_range("2026-10", "2027-07", freq="M").to_timestamp()
    monthly = pd.Series(np.linspace(1.7e6, 1.9e6, len(months)), index=months)
    weekly = monthly_to_weekly(monthly, weights, timeline)
    daily = monthly_to_daily(monthly, weights, timeline)
    back = weekly_to_monthly(weekly, daily, timeline)[0]
    # Splitting by plain weights instead is only approximate where rates change.
    approx = weekly_to_monthly(weekly, weights, timeline)[0]
    np.testing.assert_allclose(approx.to_numpy(), back.to_numpy(), rtol=0.02)
    expected = monthly.copy()
    expected.index = expected.index.to_period("M").to_timestamp(how="end").normalize()
    np.testing.assert_allclose(back.to_numpy(), expected.reindex(back.index).to_numpy(), rtol=1e-12)
    assert back.index[0] == pd.Timestamp("2026-10-31")


def test_monthly_to_weekly_refuses_missing_months() -> None:
    origin = pd.Timestamp("2026-09-30")
    timeline = Timeline(origin, 10)
    weights = _weights("2026-09-01", "2027-01-31")
    monthly = pd.Series([1.0], index=[pd.Timestamp("2026-10-01")])
    with pytest.raises(KeyError, match="No monthly value"):
        monthly_to_weekly(monthly, weights, timeline)


def test_month_end_interpolation_hits_ticks_exactly() -> None:
    # 2026-09-30 + 28 days = 2026-10-28 (tick 4); October ends 3 days later.
    timeline = Timeline(pd.Timestamp("2026-09-30"), 9)
    stocks = np.arange(10, dtype=float)[None, :, None] * np.ones((1, 10, 3))
    ends, out = month_end_stocks(stocks, timeline)
    assert list(ends) == [pd.Timestamp("2026-10-31"), pd.Timestamp("2026-11-30")]
    np.testing.assert_allclose(out[0, 0], 4 + 3 / 7)
    np.testing.assert_allclose(out[0, 1], 8 + 5 / 7)


def test_percentile_wait() -> None:
    dist = np.array([10.0, 10.0, 10.0, 10.0, 0.0])
    np.testing.assert_allclose(percentile_wait(dist, 0.5), 2.0)
    np.testing.assert_allclose(percentile_wait(dist, 0.25), 1.0)
    np.testing.assert_allclose(percentile_wait(np.array([1.0, 0.0, 9.0]), 0.92), 2.0)  # open band


def test_analysis_package_is_pure() -> None:
    """The model code must not do I/O or depend on the app or pipeline layers."""
    banned_modules = {"dash", "httpx", "requests", "openpyxl", "rtt_sim.pipeline", "rtt_sim.app"}
    banned_calls = {
        "open",
        "read_parquet",
        "read_csv",
        "to_parquet",
        "to_csv",
        "read_text",
        "write_text",
    }
    root = Path(__file__).parents[1] / "src" / "rtt_sim" / "analysis"
    for path in root.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import | ast.ImportFrom):
                names = (
                    [a.name for a in node.names]
                    if isinstance(node, ast.Import)
                    else [node.module or ""]
                )
                for name in names:
                    assert not any(name == b or name.startswith(b + ".") for b in banned_modules), (
                        f"{path.name} imports {name}"
                    )
            if isinstance(node, ast.Call):
                func = node.func
                name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
                assert name not in banned_calls, f"{path.name} calls {name}"
