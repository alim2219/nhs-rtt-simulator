"""Engine tests: conservation, bounds, ageing, capacity, monotonicity, steady state."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from rtt_sim.analysis.engine import EngineParams, simulate
from rtt_sim.analysis.timeline import Timeline, month_end_stocks
from tests.reference_daily import simulate_daily

K = 105


def realistic_params(k: int = K) -> EngineParams:
    """Priority curves shaped like the data: early non-admitted stops, long-wait jumps."""
    a = np.arange(k, dtype=float)
    s_n = 1.0 + 1.5 * np.exp(-a / 2) + 1.5 * (a >= 52) + 2.0 * (a >= 65)
    s_a = 0.3 + 0.0 * a + 1.2 * (a >= 52) + 2.5 * (a >= 65)
    mu = np.full(k, 0.008) + 0.004 * (a >= 18)
    return EngineParams(s_a, s_n, mu)


def geometric_list(total: float, decay: float = 0.97, k: int = K) -> np.ndarray:
    w = decay ** np.arange(k)
    return total * w / w.sum()


def p18(stocks: np.ndarray) -> np.ndarray:
    return stocks[..., :18].sum(axis=-1) / stocks.sum(axis=-1)


# --------------------------------------------------------------------------- conservation


def test_flows_balance_exactly_every_week() -> None:
    rng = np.random.default_rng(1)
    weeks = 60
    run = simulate(
        geometric_list(7.4e6),
        rng.uniform(3.8e5, 4.6e5, weeks),
        rng.uniform(6e4, 8e4, weeks),
        rng.uniform(2.6e5, 3.1e5, weeks),
        realistic_params(),
    )
    n = run.waiting_list[0]
    change = np.diff(n)
    flows = run.starts[0] - run.admitted[0] - run.nonadmitted[0] - run.removals[0]
    np.testing.assert_allclose(change, flows, rtol=0, atol=1e-6 * n.max())


def test_capacity_is_used_exactly_when_binding() -> None:
    weeks = 30
    cap_a, cap_n = np.full(weeks, 70_000.0), np.full(weeks, 290_000.0)
    run = simulate(
        geometric_list(7.4e6), np.full(weeks, 420_000.0), cap_a, cap_n, realistic_params()
    )
    np.testing.assert_allclose(run.admitted[0], cap_a, rtol=1e-7)
    np.testing.assert_allclose(run.nonadmitted[0], cap_n, rtol=1e-7)
    assert np.all(run.capacity_shortfall == 0)


def test_removal_targets_are_met_when_replaying_history() -> None:
    weeks = 20
    targets = np.linspace(50_000, 70_000, weeks)
    run = simulate(
        geometric_list(7.4e6),
        np.full(weeks, 420_000.0),
        np.full(weeks, 70_000.0),
        np.full(weeks, 290_000.0),
        realistic_params(),
        removal_targets=targets,
    )
    np.testing.assert_allclose(run.removals[0], targets, rtol=1e-7)
    np.testing.assert_allclose(run.admitted[0], 70_000.0, rtol=1e-7)
    flows = run.starts[0] - run.admitted[0] - run.nonadmitted[0] - run.removals[0]
    np.testing.assert_allclose(np.diff(run.waiting_list[0]), flows, atol=1e-3)


def test_excess_capacity_is_reported_not_forced() -> None:
    weeks = 20
    run = simulate(
        geometric_list(1e5),
        np.full(weeks, 1_000.0),
        np.full(weeks, 5e6),
        np.full(weeks, 5e6),
        realistic_params(),
    )
    assert np.all(run.stocks >= 0)
    assert run.capacity_shortfall[0, 0] > 0
    assert run.waiting_list[0, -1] < 2_000


# --------------------------------------------------------------------------- bounds


@settings(max_examples=60, deadline=None)
@given(
    total=st.floats(0, 1e7),
    decay=st.floats(0.5, 0.999),
    start=st.floats(0, 1e6),
    cap_a=st.floats(0, 1e7),
    cap_n=st.floats(0, 1e7),
    mu=st.floats(0, 2.0),
)
def test_stocks_never_negative_or_nan(
    total: float, decay: float, start: float, cap_a: float, cap_n: float, mu: float
) -> None:
    k = 20
    params = EngineParams(np.linspace(0.1, 3, k), np.linspace(2, 0.5, k), np.full(k, mu))
    weeks = 8
    run = simulate(
        geometric_list(total, decay, k),
        np.full(weeks, start),
        np.full(weeks, cap_a),
        np.full(weeks, cap_n),
        params,
    )
    assert np.all(np.isfinite(run.stocks)) and np.all(run.stocks >= -1e-9)
    flows = run.starts[0] - run.admitted[0] - run.nonadmitted[0] - run.removals[0]
    np.testing.assert_allclose(
        np.diff(run.waiting_list[0]), flows, atol=1e-6 * max(1.0, total + start * weeks)
    )


# --------------------------------------------------------------------------- ageing


def test_cohort_ages_one_band_per_week_and_top_band_absorbs() -> None:
    k = 6
    params = EngineParams(np.zeros(k), np.zeros(k), np.zeros(k))
    initial = np.zeros(k)
    initial[2] = 100.0
    run = simulate(initial, np.zeros(6), np.zeros(6), np.zeros(6), params)
    for week in range(1, 7):
        expected = np.zeros(k)
        expected[min(2 + week, k - 1)] = 100.0
        np.testing.assert_allclose(run.stocks[0, week], expected)


def test_new_arrivals_land_in_band_zero() -> None:
    k = 5
    params = EngineParams(np.zeros(k), np.zeros(k), np.zeros(k))
    run = simulate(np.zeros(k), np.array([10.0, 20.0]), np.zeros(2), np.zeros(2), params)
    np.testing.assert_allclose(run.stocks[0, 1], [10, 0, 0, 0, 0])
    np.testing.assert_allclose(run.stocks[0, 2], [20, 10, 0, 0, 0])


# --------------------------------------------------------------------------- monotonicity


def test_more_capacity_never_worsens_the_outcome() -> None:
    weeks = 120
    multipliers = np.linspace(0.9, 1.3, 9)
    cap_a = 70_000.0 * multipliers[:, None] * np.ones(weeks)
    cap_n = 290_000.0 * multipliers[:, None] * np.ones(weeks)
    run = simulate(
        geometric_list(7.4e6), np.full(weeks, 420_000.0), cap_a, cap_n, realistic_params()
    )
    final_share = p18(run.stocks[:, -1])
    final_list = run.waiting_list[:, -1]
    assert np.all(np.diff(final_share) >= -1e-9)
    assert np.all(np.diff(final_list) <= 1e-6)


def test_more_referrals_never_shrink_the_list() -> None:
    weeks = 80
    starts = 420_000.0 * np.linspace(0.9, 1.2, 7)[:, None] * np.ones(weeks)
    run = simulate(
        geometric_list(7.4e6),
        starts,
        np.full(weeks, 70_000.0),
        np.full(weeks, 290_000.0),
        realistic_params(),
    )
    assert np.all(np.diff(run.waiting_list[:, -1]) >= -1e-6)


# --------------------------------------------------------------------------- steady state


def test_matches_analytical_steady_state_with_constant_removal() -> None:
    # With no capacity and a constant removal intensity, each cohort decays
    # geometrically: n(a) = r e^{-mu/2} e^{-mu a}, top band summed to infinity.
    k, mu, r = 40, 0.05, 1_000.0
    params = EngineParams(np.zeros(k), np.zeros(k), np.full(k, mu))
    weeks = 3_000
    run = simulate(np.zeros(k), np.full(weeks, r), np.zeros(weeks), np.zeros(weeks), params)
    a = np.arange(k)
    expected = r * np.exp(-mu / 2) * np.exp(-mu * a)
    expected[-1] = r * np.exp(-mu / 2) * np.exp(-mu * (k - 1)) / (1 - np.exp(-mu))
    np.testing.assert_allclose(run.stocks[0, -1], expected, rtol=1e-8)
    # Little's law: list = throughput x mean time in system.
    throughput = run.removals[0, -1]
    np.testing.assert_allclose(throughput, r, rtol=1e-8)


def test_littles_law_in_capacity_led_steady_state() -> None:
    k = K
    weeks = 900
    run = simulate(
        geometric_list(4e6),
        np.full(weeks, 400_000.0),
        np.full(weeks, 70_000.0),
        np.full(weeks, 300_000.0),
        realistic_params(k),
    )
    final = run.stocks[0, -1]
    mean_wait = (final * (np.arange(k) + 0.5)).sum() / final.sum()
    throughput = run.admitted[0, -1] + run.nonadmitted[0, -1] + run.removals[0, -1]
    np.testing.assert_allclose(throughput, 400_000.0, rtol=1e-4)
    # Mean wait of those still waiting differs from mean time in system for
    # non-exponential exits, so check only the order of magnitude here.
    assert 0.3 < mean_wait / (final.sum() / throughput) < 3


# --------------------------------------------------------------------------- daily reference


def test_weekly_engine_with_interpolation_matches_daily_reference() -> None:
    origin = pd.Timestamp("2026-09-30")
    timeline = Timeline(origin, 26)
    days = timeline.days
    weights = pd.Series(np.where(days.day_of_week < 5, 1.0, 0.15), index=days)
    w = weights.to_numpy()
    starts_d = 1.83e6 * 12 / 365 * w / w.mean()
    cap_a_d = 0.31e6 * 12 / 365 * w / w.mean()
    cap_n_d = 1.26e6 * 12 / 365 * w / w.mean()
    params = realistic_params()
    initial = geometric_list(7.4e6, 0.965)
    # Ages 0..6 days within each band arrived on origin, origin - 1, ... origin - 6.
    age_weights = np.array(
        [1.0 if (origin - pd.Timedelta(days=j)).day_of_week < 5 else 0.15 for j in range(7)]
    )

    daily = simulate_daily(initial, starts_d, cap_a_d, cap_n_d, params, age_weights)
    weekly = simulate(
        initial,
        starts_d.reshape(-1, 7).sum(1),
        cap_a_d.reshape(-1, 7).sum(1),
        cap_n_d.reshape(-1, 7).sum(1),
        params,
    )
    day_index = np.array([(e - origin).days for e in timeline.month_ends()])
    truth = daily[day_index]

    _, interp = month_end_stocks(weekly.stocks, timeline, weights)
    diff_pp = 100 * np.abs(p18(interp[0]) - p18(truth))
    # Weekly discretisation itself costs about 0.1 points at most; allow 0.15.
    assert diff_pp.max() < 0.15, diff_pp
    assert np.abs(interp[0].sum(-1) / truth.sum(-1) - 1).max() < 0.002

    # Calendar-time interpolation is about twice as far off (about 0.2 points).
    _, naive = month_end_stocks(weekly.stocks, timeline)
    assert (100 * np.abs(p18(naive[0]) - p18(truth))).max() > 1.5 * diff_pp.max()


def test_params_reject_bad_input() -> None:
    with pytest.raises(ValueError, match="same length"):
        EngineParams(np.ones(3), np.ones(4), np.ones(3))
    with pytest.raises(ValueError, match="non-negative"):
        EngineParams(np.ones(3), -np.ones(3), np.ones(3))
