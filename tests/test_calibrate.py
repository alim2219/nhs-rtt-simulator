"""Calibration tests: recover known parameters from synthetic data."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rtt_sim.analysis.calibrate import (
    SERIES,
    calibration_from_frame,
    calibration_to_frame,
    fit_series,
    priority_curve,
    removal_shape,
    weighted_days,
)
from rtt_sim.analysis.engine import EngineParams, simulate, stop_band_exits
from rtt_sim.analysis.timeline import DayWeights
from rtt_sim.config import PROCESSED_DIR
from rtt_sim.pipeline.calendar import build_calendar, govuk_bank_holidays

FEED = Path(__file__).parent / "fixtures" / "bank-holidays.json"


@pytest.fixture(scope="module")
def calendar() -> pd.DataFrame:
    rescheduled = pd.Series(
        {pd.Timestamp("2023-07-13") + pd.Timedelta(days=i): 40_000.0 for i in range(5)}
    )
    return build_calendar(
        date(2015, 1, 1), date(2027, 12, 31), govuk_bank_holidays(FEED), set(), rescheduled
    )


def test_fit_series_recovers_known_parameters(calendar: pd.DataFrame) -> None:
    rng = np.random.default_rng(3)
    true_w = DayWeights(weekend=0.10, bank_holiday=0.20)
    months = pd.date_range("2015-10-01", "2026-09-01", freq="MS")
    effects = 1 + 0.05 * np.sin(np.arange(12))
    effects /= effects.mean()
    t = np.arange(len(months)) / 12.0
    omega = weighted_days(calendar, true_w).reindex(months).to_numpy()
    resched = (
        calendar.set_index("date")["rescheduled"]
        .groupby(calendar["date"].dt.to_period("M").to_numpy())
        .sum()
    )
    resched = resched.reindex(months.to_period("M")).fillna(0).to_numpy()
    level = 60_000 * omega * effects[months.month - 1] * 1.03**t
    beta = 0.3
    volume = level * (1 - beta * resched / level) * np.exp(rng.normal(0, 0.003, len(months)))
    monthly = pd.DataFrame({"admitted": volume, "rescheduled": resched}, index=months)

    fit = fit_series(monthly, calendar, "admitted")
    assert fit.weights.weekend == pytest.approx(0.10, abs=0.051)
    assert fit.weights.bank_holiday == pytest.approx(0.20, abs=0.051)
    np.testing.assert_allclose(fit.month_effects, effects, atol=0.01)
    assert fit.trend_growth == pytest.approx(0.03, abs=0.004)
    assert fit.strike_loss_per_rescheduled == pytest.approx(beta, abs=0.1)
    assert fit.r_squared > 0.95


def _monthly_blocks(params: EngineParams, weeks_per_block: int = 4, blocks: int = 10):
    """Run the engine and cut it into 4-week 'months' of stops and month-end stocks."""
    k = params.n_bands
    initial = 4e6 * 0.97 ** np.arange(k) / (0.97 ** np.arange(k)).sum()
    weeks = weeks_per_block * blocks
    run = simulate(
        initial,
        np.full(weeks, 400_000.0),
        np.full(weeks, 70_000.0),
        np.full(weeks, 280_000.0),
        params,
        record_bands=True,
    )
    stops = stop_band_exits(run.exits_by_band)  # (3, 1, T, K)
    by_block = stops[:, 0].reshape(3, blocks, weeks_per_block, k).sum(axis=2)
    ends = run.stocks[0, weeks_per_block::weeks_per_block]
    starts = run.stocks[0, :-1:weeks_per_block][:blocks]
    return by_block, starts, ends[:blocks]


def test_priority_curves_are_recovered_from_simulated_data() -> None:
    k = 60
    a = np.arange(k)
    true_n = 1 + 1.5 * np.exp(-a / 2) + 1.5 * (a >= 40)
    true_a = 0.4 + 0.02 * a
    params = EngineParams(true_a, true_n, np.full(k, 0.01))
    stops, starts, ends = _monthly_blocks(params)
    for est_input, truth in ((stops[0], true_a), (stops[1], true_n)):
        est = priority_curve(est_input, starts, ends)
        rel = est / truth
        rel = rel / np.median(rel)
        # Shape recovered within 10% wherever the curve is smooth. At a step (week 40)
        # the estimate blurs over the two bands either side, because people cross
        # bands mid-month.
        smooth = np.r_[0:39, 41:55]
        assert np.all(np.abs(rel[smooth] - 1) < 0.10), np.round(rel, 2)
    est_n = priority_curve(stops[1], starts, ends)
    assert est_n[42] / est_n[37] > 1.4  # the step itself survives


def test_removal_shape_helper() -> None:
    shape = removal_shape(np.log(np.array([2.0, 4.0, 4.0, 3.0, 3.0])), 60)
    np.testing.assert_allclose(shape[[0, 4, 13, 59]], [1, 2, 4, 3])


def test_calibration_round_trips_through_its_table() -> None:
    path = PROCESSED_DIR / "parameters.parquet"
    if not path.exists():
        pytest.skip("parameters not built")
    frame = pd.read_parquet(path)
    cal = calibration_from_frame(frame)
    again = calibration_to_frame(cal)
    pd.testing.assert_frame_equal(frame.reset_index(drop=True), again.reset_index(drop=True))
    assert set(cal.fits) == set(SERIES)
    assert cal.n_bands == 105
