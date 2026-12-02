"""Levers, presets and the target solver, on the committed calibration."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rtt_sim.analysis.scenario import (
    Levers,
    monthly_drivers,
    project,
    share_at,
    strike_schedule,
)
from rtt_sim.analysis.solver import solve
from rtt_sim.config import PROCESSED_DIR, TARGET_DATE, TARGET_SHARE

pytestmark = pytest.mark.skipif(
    not (PROCESSED_DIR / "parameters.parquet").exists(), reason="model not built"
)
DEADLINE = pd.Timestamp(TARGET_DATE)


@pytest.fixture(scope="module")
def ctx():
    from rtt_sim.app.data import load_context

    return load_context()


def test_status_quo_reproduces_each_trend(ctx) -> None:
    drv = monthly_drivers(ctx, ctx.status_quo())
    cal = ctx.calibration
    for series in ("starts", "admitted", "nonadmitted"):
        # Remove month and working-day effects; what is left must grow at the trend.
        fit = cal.fits[series]
        from rtt_sim.analysis.calibrate import weighted_days

        omega = weighted_days(ctx.calendar, fit.weights).reindex(drv.index).to_numpy()
        underlying = drv[series] / (omega * fit.month_effects[drv.index.month - 1])
        growth = (underlying.iloc[12] / underlying.iloc[0]) - 1
        assert growth == pytest.approx(fit.trend_growth, abs=1e-9)


def test_levers_move_capacity_as_documented(ctx) -> None:
    sq = ctx.status_quo()
    base = monthly_drivers(ctx, sq)
    more_is = monthly_drivers(ctx, sq.with_(independent_sector_change=1.0))
    share = ctx.calibration.independent_share
    np.testing.assert_allclose(more_is["admitted"] / base["admitted"], 1 + share["admitted"])
    winter = monthly_drivers(ctx, sq.with_(severe_winter=True))
    ratio = winter["nonadmitted"] / base["nonadmitted"]
    is_winter = base.index.month.isin([12, 1, 2])
    expected = 1 - ctx.calibration.fits["nonadmitted"].winter_shortfall
    np.testing.assert_allclose(ratio[is_winter], expected)
    np.testing.assert_allclose(ratio[~is_winter], 1.0)
    faster = monthly_drivers(ctx, sq.with_(capacity_growth=sq.capacity_growth + 0.05))
    assert (faster["admitted"].iloc[1:] > base["admitted"].iloc[1:]).all()


def test_strike_schedule_delivers_the_requested_days() -> None:
    months = pd.date_range("2026-10-01", periods=36, freq="MS")
    out = strike_schedule(months, days_per_year=12, per_day=1_000.0)
    yearly = out.groupby(np.arange(36) // 12).sum()
    np.testing.assert_allclose(yearly, 12_000.0)
    assert (out > 0).sum() == 9  # three rounds (5 + 5 + 2 days) a year
    assert strike_schedule(months, 0, 1_000.0).sum() == 0


def test_strikes_and_severe_winters_never_help(ctx) -> None:
    sq = ctx.status_quo()
    pr = project(ctx, [sq, sq.with_(strike_days_per_year=20), sq.with_(severe_winter=True)])
    final = pr.within_18w_share[:, -1]
    assert final[1] <= final[0] and final[2] <= final[0]
    assert pr.waiting_list[1, -1] >= pr.waiting_list[0, -1]


def test_solver_finds_the_smallest_capacity_growth(ctx) -> None:
    sq = ctx.status_quo()
    result = solve(ctx, sq, "capacity_growth", TARGET_SHARE, DEADLINE, -0.02, 0.25)
    assert result.reachable and result.monotonic
    assert result.share_at_deadline >= TARGET_SHARE
    just_below = project(ctx, [sq.with_(capacity_growth=result.value - 0.002)])
    assert share_at(just_below, DEADLINE)[0] < TARGET_SHARE


def test_solver_reports_unreachable_targets(ctx) -> None:
    result = solve(
        ctx, ctx.status_quo(), "productivity_growth", TARGET_SHARE, DEADLINE, 0.0, 0.03, grid=9
    )
    assert not result.reachable and result.value is None
    assert result.share_at_deadline < TARGET_SHARE


def test_presets_load_and_use_known_levers(ctx) -> None:
    from rtt_sim.app.data import lever_specs, levers_from_display, preset_display, presets

    keys = {s.key for s in lever_specs()}
    for preset in presets():
        assert set(preset.levers) <= keys
        lv = levers_from_display(preset_display(ctx, preset))
        assert isinstance(lv, Levers)
    assert next(p.key for p in presets()) == "status_quo"


def test_prioritisation_batches_in_order_and_helps(ctx) -> None:
    sq = ctx.status_quo()
    mixed = [sq, sq.with_(prioritisation=1.0), sq.with_(prioritisation=0.5), sq]
    pr = project(ctx, mixed)
    alone = project(ctx, [sq.with_(prioritisation=1.0)])
    np.testing.assert_allclose(pr.within_18w_share[1], alone.within_18w_share[0])
    np.testing.assert_allclose(pr.within_18w_share[0], pr.within_18w_share[3])
    final = share_at(pr, DEADLINE)
    assert final[0] < final[2] < final[1]
