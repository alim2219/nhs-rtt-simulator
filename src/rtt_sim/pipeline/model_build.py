"""Calibrate the model and run the backtests, writing results to ``data/processed``.

This is the I/O wrapper around the pure code in :mod:`rtt_sim.analysis`. The app
reads only what this step writes.
"""

from __future__ import annotations

import logging
from datetime import date

import pandas as pd
import yaml

from rtt_sim.analysis.backtest import AcceptanceCriteria, forecast_errors, run_backtest
from rtt_sim.analysis.calibrate import (
    calibrate,
    calibration_to_frame,
    monthly_inputs,
    scaled_distributions,
)
from rtt_sim.analysis.scenario import (
    apply_settings,
    make_context,
    strike_loss_from_estimate,
)
from rtt_sim.analysis.solver import SEARCH_RANGES, solve
from rtt_sim.config import CONFIG_DIR, HORIZON_END, PROCESSED_DIR, TARGET_DATE, TARGET_SHARE

log = logging.getLogger("rtt_sim.pipeline")

#: Backtest origins and lengths: pre-COVID, before the 2025-26 priority shift, and current.
BACKTESTS = (("2018-03-01", 23), ("2025-09-01", 12), ("2026-03-01", 6))

#: Origins for the past-forecast-error ranges: every two months, outside the COVID years.
ERROR_ORIGINS = (("2016-12-01", "2019-02-01"), ("2022-12-01", "2025-09-01"))


def load_external() -> dict:
    """Read the published estimates in ``config/external_estimates.yaml``."""
    return yaml.safe_load((CONFIG_DIR / "external_estimates.yaml").read_text(encoding="utf-8"))


def _read(name: str) -> pd.DataFrame:
    return pd.read_parquet(PROCESSED_DIR / f"{name}.parquet")


def build_model() -> None:
    """Calibrate to the latest month, save parameters, starting state and backtests."""
    flows, bands = _read("national_flows"), _read("wait_bands")
    calendar, totals = _read("calendar"), _read("extract_totals")
    ext = load_external()

    impact = ext["strike_list_impact"]
    strike_loss = strike_loss_from_estimate(
        calendar,
        float(impact["value"]),
        pd.Timestamp(impact["period_start"]),
        pd.Timestamp(impact["period_end"]),
    )
    productivity = float(ext["productivity_ambition"]["value"])
    external = pd.DataFrame(
        [
            {
                "key": "strike_loss_per_rescheduled",
                "value": strike_loss,
                "source": impact["source"],
            },
            {
                "key": "productivity_status_quo",
                "value": productivity,
                "source": ext["productivity_ambition"]["source"],
            },
        ]
    )
    external.to_parquet(PROCESSED_DIR / "external.parquet", index=False)

    train_end = flows["month"].max()
    log.info("Calibrating to %s", train_end.date())
    cal = calibrate(flows, bands, calendar, totals, train_end)
    calibration_to_frame(cal).to_parquet(PROCESSED_DIR / "parameters.parquet", index=False)

    monthly = monthly_inputs(flows, calendar, train_end)
    initial = scaled_distributions(bands, monthly, pd.DatetimeIndex([train_end]), cal.n_bands)
    pd.DataFrame({"band": range(cal.n_bands), "count": initial["incomplete"][0]}).assign(
        month=train_end
    ).to_parquet(PROCESSED_DIR / "initial_state.parquet", index=False)

    # Presets that ask the solver: answer them now so the app responds instantly,
    # even on a small server.
    ctx = make_context(
        cal,
        calendar,
        initial["incomplete"][0],
        pd.Timestamp(HORIZON_END),
        productivity,
        strike_loss,
    )
    scenarios = yaml.safe_load((CONFIG_DIR / "scenarios.yaml").read_text(encoding="utf-8"))
    solutions = []
    for preset in scenarios["scenarios"]:
        lever = preset.get("solve")
        if not lever:
            continue
        base = apply_settings(ctx.status_quo(), preset.get("levers") or {})
        lo, hi = SEARCH_RANGES[lever]
        res = solve(ctx, base, lever, TARGET_SHARE, pd.Timestamp(TARGET_DATE), lo, hi)
        log.info("Preset %s: %s = %s", preset["key"], lever, res.value)
        solutions.append(
            {
                "key": preset["key"],
                "lever": lever,
                "value": res.value,
                "reachable": res.reachable,
                "share_at_deadline": res.share_at_deadline,
                "best_value": res.best_value,
                "first_hit": res.first_hit,
                "monotonic": res.monotonic,
                "train_end": train_end,
            }
        )
    pd.DataFrame(solutions).to_parquet(PROCESSED_DIR / "preset_solutions.parquet", index=False)

    tables, scores = [], []
    criteria = AcceptanceCriteria()
    for origin, months in BACKTESTS:
        log.info("Backtest from %s (%d months)", origin, months)
        c = calibrate(flows, bands, calendar, totals, pd.Timestamp(origin))
        result = run_backtest(
            c, flows, bands, calendar, months, productivity, strike_loss, criteria
        )
        tables.append(result.table.rename_axis("month_end").reset_index().assign(origin=origin))
        for metric, value in result.scores.items():
            scores.append({"origin": origin, "metric": metric, "value": value})
        for check, ok in result.passed.items():
            scores.append({"origin": origin, "metric": f"pass:{check}", "value": float(ok)})
        log.info("  %s", {k: ("pass" if v else "FAIL") for k, v in result.passed.items()})
    pd.concat(tables, ignore_index=True).to_parquet(
        PROCESSED_DIR / "backtests.parquet", index=False
    )
    pd.DataFrame(scores).to_parquet(PROCESSED_DIR / "backtest_scores.parquet", index=False)

    origins = [o for a, b in ERROR_ORIGINS for o in pd.date_range(a, b, freq="2MS")]
    log.info("Past forecast errors from %d origins", len(origins))
    errors = forecast_errors(flows, bands, calendar, totals, origins, productivity, strike_loss)
    errors.to_parquet(PROCESSED_DIR / "forecast_errors.parquet", index=False)
    pd.DataFrame([{"built": date.today().isoformat(), "train_end": train_end}]).to_parquet(
        PROCESSED_DIR / "model_meta.parquet", index=False
    )
