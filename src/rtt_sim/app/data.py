"""Load everything the app needs from ``data/processed`` and ``config``.

The app never touches raw data or the network: it reads the parquet files the
pipeline writes, plus the lever and scenario definitions in ``config``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import pandas as pd
import yaml

from rtt_sim.analysis.calibrate import calibration_from_frame
from rtt_sim.analysis.scenario import (
    PERCENT_LEVERS,
    Context,
    Levers,
    make_context,
    project,
)
from rtt_sim.analysis.solver import SolverResult
from rtt_sim.analysis.uncertainty import ErrorModel, fit_error_model
from rtt_sim.config import CONFIG_DIR, HORIZON_END, PROCESSED_DIR


@dataclass(frozen=True)
class LeverSpec:
    """One lever's definition from ``config/levers.yaml``."""

    key: str
    group: str
    label: str
    unit: str
    help: str
    default: Any
    min: float | None = None
    max: float | None = None
    step: float | None = None

    @property
    def is_toggle(self) -> bool:
        """Whether the lever is an on/off switch."""
        return self.unit == "toggle"


@dataclass(frozen=True)
class Preset:
    """A preset scenario ("level")."""

    key: str
    level: int
    title: str
    blurb: str
    levers: dict[str, Any]
    solve: str | None = None


def _read(name: str) -> pd.DataFrame:
    path = PROCESSED_DIR / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing. Build it with `uv run python -m rtt_sim.pipeline all`."
        )
    return pd.read_parquet(path)


@lru_cache(maxsize=1)
def load_context() -> Context:
    """Projection context from the latest calibration."""
    cal = calibration_from_frame(_read("parameters"))
    external = _read("external").set_index("key")["value"]
    initial = _read("initial_state").sort_values("band")["count"].to_numpy()
    return make_context(
        cal,
        _read("calendar"),
        initial,
        pd.Timestamp(HORIZON_END),
        float(external["productivity_status_quo"]),
        float(external["strike_loss_per_rescheduled"]),
    )


@lru_cache(maxsize=1)
def load_history() -> pd.DataFrame:
    """Published monthly history, indexed by month end."""
    flows = _read("national_flows").set_index("month")
    flows.index = flows.index + pd.offsets.MonthEnd(0)
    return flows


@lru_cache(maxsize=1)
def load_backtests() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Backtest tables and scores."""
    return _read("backtests"), _read("backtest_scores")


@lru_cache(maxsize=1)
def status_quo_projection() -> pd.DataFrame:
    """The status quo run, computed once per process (it never changes)."""
    ctx = load_context()
    return project(ctx, [ctx.status_quo()]).frame()


@lru_cache(maxsize=1)
def preset_solutions() -> dict[str, SolverResult]:
    """Solver answers for presets, precomputed by the pipeline for this calibration."""
    path = PROCESSED_DIR / "preset_solutions.parquet"
    if not path.exists():
        return {}
    df = pd.read_parquet(path)
    train_end = load_context().calibration.train_end
    out = {}
    for row in df.itertuples():
        if pd.Timestamp(row.train_end) != train_end:
            continue  # stale: built for an older calibration
        hit = None if pd.isna(row.first_hit) else pd.Timestamp(row.first_hit)
        value = None if pd.isna(row.value) else float(row.value)
        out[row.key] = SolverResult(
            row.lever,
            value,
            bool(row.reachable),
            float(row.share_at_deadline),
            float(row.best_value),
            hit,
            bool(row.monotonic),
        )
    return out


@lru_cache(maxsize=1)
def error_model() -> ErrorModel:
    """Forecast-error model for the uncertainty ranges."""
    return fit_error_model(_read("forecast_errors"))


@lru_cache(maxsize=1)
def load_rounds() -> pd.DataFrame:
    """Industrial action rounds (for the assumptions panel)."""
    return _read("industrial_action")


@lru_cache(maxsize=1)
def lever_specs() -> tuple[LeverSpec, ...]:
    """Lever definitions, in display order."""
    raw = yaml.safe_load((CONFIG_DIR / "levers.yaml").read_text(encoding="utf-8"))
    return tuple(LeverSpec(**item) for item in raw["levers"])


@lru_cache(maxsize=1)
def presets() -> tuple[Preset, ...]:
    """Preset scenarios, in level order."""
    raw = yaml.safe_load((CONFIG_DIR / "scenarios.yaml").read_text(encoding="utf-8"))
    return tuple(sorted((Preset(**item) for item in raw["scenarios"]), key=lambda p: p.level))


def default_display(ctx: Context) -> dict[str, Any]:
    """Status quo lever values in display units."""
    sq = ctx.status_quo()
    out: dict[str, Any] = {}
    for spec in lever_specs():
        if spec.default == "status_quo":
            out[spec.key] = round(100 * getattr(sq, spec.key), 2)
        else:
            out[spec.key] = spec.default
    return out


def preset_display(ctx: Context, preset: Preset) -> dict[str, Any]:
    """Display values for a preset (its levers on top of the status quo)."""
    values = default_display(ctx)
    values.update(preset.levers)
    return values


def levers_from_display(values: dict[str, Any]) -> Levers:
    """Convert display values (percent, days, toggles) to model levers."""
    kwargs: dict[str, Any] = {}
    for key, value in values.items():
        if key in PERCENT_LEVERS:
            kwargs[key] = float(value) / 100.0
        elif key == "severe_winter":
            kwargs[key] = bool(value)
        else:
            kwargs[key] = float(value)
    return Levers(**kwargs)
