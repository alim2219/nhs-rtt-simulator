"""A slow daily-tick version of the engine, used only to check the weekly engine.

Waits are tracked in days, so month ends need no interpolation. If the weekly
engine plus month-end interpolation agrees with this model, the weekly
shortcut is safe for the headline 18-week measure.
"""

from __future__ import annotations

import numpy as np

from rtt_sim.analysis.engine import EngineParams, solve_thetas


def to_daily_bins(weekly: np.ndarray, age_weights: np.ndarray | None = None) -> np.ndarray:
    """Split each one-week band over its seven day-bins; the open band stays open.

    Args:
        weekly: ``(..., K)`` stocks by week band.
        age_weights: ``(7,)`` relative arrivals for ages 0..6 days within a band
            (reflecting which weekdays those ages fell on). Even split if omitted.
    """
    k = weekly.shape[-1]
    w = np.ones(7) if age_weights is None else np.asarray(age_weights, dtype=float)
    w = w / w.sum()
    days = (weekly[..., : k - 1, None] * w).reshape(*weekly.shape[:-1], 7 * (k - 1))
    return np.concatenate([days, weekly[..., k - 1 :]], axis=-1)


def to_weekly_bins(daily: np.ndarray, k: int) -> np.ndarray:
    """Sum day-bins back into one-week bands."""
    weeks = daily[..., : 7 * (k - 1)].reshape(*daily.shape[:-1], k - 1, 7).sum(axis=-1)
    return np.concatenate([weeks, daily[..., 7 * (k - 1) :]], axis=-1)


def simulate_daily(
    initial_weekly: np.ndarray,
    starts: np.ndarray,
    cap_a: np.ndarray,
    cap_n: np.ndarray,
    params: EngineParams,
    age_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Run day by day and return weekly-band stocks at the end of every day.

    Args:
        initial_weekly: ``(K,)`` starting stocks by week band.
        starts, cap_a, cap_n: ``(D,)`` daily flows.
        params: The same parameters the weekly engine uses (weekly intensities).
        age_weights: Within-band split of the starting stocks (see :func:`to_daily_bins`).

    Returns:
        ``(D + 1, K)`` stocks by week band at the end of each day.
    """
    k = params.n_bands
    day_bins = 7 * (k - 1) + 1
    week_of_bin = np.minimum(np.arange(day_bins) // 7, k - 1)
    s_a = params.priority_admitted[week_of_bin]
    s_n = params.priority_nonadmitted[week_of_bin]
    mu = params.removal_rate[week_of_bin] / 7.0
    exposure = np.concatenate([[params.new_exposure], np.ones(day_bins)])
    s_a_ext = np.concatenate([s_a[:1], s_a])
    s_n_ext = np.concatenate([s_n[:1], s_n])
    mu_ext = np.concatenate([mu[:1], mu])

    n = to_daily_bins(initial_weekly, age_weights)[None, :]
    out = np.empty((len(starts) + 1, k))
    out[0] = to_weekly_bins(n[0], k)
    for d in range(len(starts)):
        x = np.concatenate([[[starts[d]]], n], axis=1)
        th_a, th_n = solve_thetas(
            x, exposure, s_a_ext, s_n_ext, mu_ext, np.array([cap_a[d]]), np.array([cap_n[d]])
        )
        a = th_a[:, None] * s_a_ext
        b = th_n[:, None] * s_n_ext
        s = a + b + mu_ext + 1e-12
        p = 1 - np.exp(-s * exposure)
        surv = x - x * p
        # x: index 0 = new arrivals, 1 + j = day-bin j (the last day-bin is open-ended).
        n = np.concatenate(
            [
                surv[:, :1],
                surv[:, 1 : day_bins - 1],
                surv[:, day_bins - 1 : day_bins] + surv[:, day_bins : day_bins + 1],
            ],
            axis=1,
        )
        out[d + 1] = to_weekly_bins(n[0], k)
    return out
