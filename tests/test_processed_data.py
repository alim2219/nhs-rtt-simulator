"""Data-contract tests on the committed processed tables.

These pin down what was verified about the sources, so a refresh that changes
any of it fails here before it can reach the model.
"""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from rtt_sim.config import PROCESSED_DIR
from rtt_sim.pipeline.industrial_action import load_rounds, strike_days
from rtt_sim.pipeline.schemas import NationalFlows, calendar_schema, wait_band_schema


def _load(name: str) -> pd.DataFrame:
    path = PROCESSED_DIR / f"{name}.parquet"
    if not path.exists():
        pytest.skip(f"{path.name} not built; run `uv run python -m rtt_sim.pipeline refresh`")
    return pd.read_parquet(path)


def test_tables_match_their_schemas() -> None:
    NationalFlows.validate(_load("national_flows"))
    wait_band_schema().validate(_load("wait_bands"))
    calendar_schema().validate(_load("calendar"))


def test_extracts_reproduce_published_england_totals_every_month() -> None:
    rec = _load("reconciliation")
    assert len(rec) >= 132
    assert (rec["list_gap"].abs() < 0.5).all(), rec.loc[rec["list_gap"].abs() >= 0.5]
    gap_pp = 100 * (rec["extract_within_18w_share"] - rec["within_18w_share_reported"]).abs()
    assert gap_pp.max() < 0.01


def test_wait_bands_have_the_right_shape_by_era() -> None:
    bands = _load("wait_bands")
    top = bands.groupby("month")["band"].max()
    assert (top[top.index < "2021-04-01"] == 52).all()
    assert (top[top.index >= "2021-04-01"] == 104).all()
    assert bands["month"].min() == pd.Timestamp("2015-10-01")


def test_latest_month_matches_phase_one_figures() -> None:
    flows = _load("national_flows").set_index("month")
    sep26 = flows.loc["2026-09-01"]
    assert sep26["waiting_list"] == pytest.approx(7_375_866)
    assert sep26["waiting_list_reported"] == pytest.approx(7_074_324)
    assert sep26["within_18w_share"] == pytest.approx(0.658485, abs=1e-6)


def test_independent_sector_share_is_plausible() -> None:
    totals = _load("extract_totals")
    recent = totals[(totals["month"] >= "2025-10-01") & totals["part"].str.startswith("completed")]
    share = recent.groupby("provider_type")["count"].sum() / recent["count"].sum()
    assert 0.07 < share["independent"] < 0.15


def test_strike_calendar_is_consistent() -> None:
    rounds = load_rounds()
    assert len(rounds) >= 25
    days = strike_days(rounds)
    assert date(2024, 1, 3) in days and date(2026, 4, 12) in days
    assert date(2026, 6, 15) not in days  # suspended round
    assert all(r.source.startswith("https://") for r in rounds)
    cal = _load("calendar").set_index("date")
    assert cal.loc["2023-04-11":"2023-04-14", "rescheduled"].sum() == pytest.approx(196_225)
