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
from rtt_sim.analysis.scenario import Context, Levers, make_context
from rtt_sim.analysis.uncertainty import ErrorModel, fit_error_model
from rtt_sim.config import CONFIG_DIR, HORIZON_END, PROCESSED_DIR

#: Levers expressed in percent in the app and as fractions in the model.
PERCENT_LEVERS = {
    "referral_growth",
    "capacity_growth",
    "productivity_growth",
    "independent_sector_change",
    "prioritisation",
}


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
