"""Uncertainty ranges from past forecast errors."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rtt_sim.analysis.uncertainty import ErrorModel, fit_error_model, range_around


def test_error_model_recovers_a_power_law() -> None:
    rng = np.random.default_rng(0)
    rows = []
    for origin in range(400):
        for h in range(1, 13):
            rows.append(
                {
                    "origin": origin,
                    "months_ahead": h,
                    "list_error": rng.normal(0, 0.01 * h),
                    "share_error": rng.normal(0, 0.005 * np.sqrt(h)),
                }
            )
    model = fit_error_model(pd.DataFrame(rows))
    assert model.list_b == pytest.approx(1.0, abs=0.06)
    assert model.share_b == pytest.approx(0.5, abs=0.06)
    assert float(model.list_sd(12)) == pytest.approx(0.12, rel=0.08)


def test_range_widens_and_par_is_an_even_chance() -> None:
    model = ErrorModel(list_a=0.01, list_b=1.0, share_a=0.005, share_b=0.5, origins=10)
    months = pd.date_range("2026-10-31", "2029-03-31", freq="ME")
    share = np.linspace(0.66, 0.92, len(months))
    proj = pd.DataFrame({"within_18w_share": share, "waiting_list": 7e6}, index=months)
    r = range_around(proj, model, pd.Timestamp("2026-09-01"), months[-1], 0.92)
    width = (r.share_hi - r.share_lo).to_numpy()
    assert np.all(np.diff(width) >= -1e-12)
    assert r.chance_of_target == pytest.approx(0.5, abs=1e-9)
    assert (r.list_lo < proj["waiting_list"]).all() and (r.list_hi > proj["waiting_list"]).all()
