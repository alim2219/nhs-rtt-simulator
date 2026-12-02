"""Uncertainty ranges from the model's own past forecast errors. Pure functions.

The approach mirrors fan charts built from past forecast errors (as the OBR
does): run the status quo forecast from many past origins, using only data
available at each, and measure how far off it was 1 to 12 months ahead. The
root-mean-square error at each horizon, extended beyond a year with a fitted
power law, sets the width of an 80% range around any scenario.

This deliberately uses the whole forecast error, bias included, and does not
try to split it into parameter and noise components: the backtests showed the
biggest misses come from things the model does not contain (shifts in
priorities, validation drives), and past errors capture those honestly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.stats import norm

Array = NDArray[np.float64]
Z80 = float(norm.ppf(0.9))  # half-width of an 80% range, in standard deviations


@dataclass(frozen=True)
class ErrorModel:
    """Forecast error size as a function of months ahead: ``sd(h) = a * h ** b``."""

    list_a: float
    list_b: float
    share_a: float
    share_b: float
    origins: int

    def list_sd(self, months_ahead: Array) -> Array:
        """Relative standard deviation of the waiting list (0.04 = 4%)."""
        return self.list_a * np.asarray(months_ahead, float) ** self.list_b

    def share_sd(self, months_ahead: Array) -> Array:
        """Standard deviation of the 18-week share (a fraction: 0.01 = 1 point)."""
        return self.share_a * np.asarray(months_ahead, float) ** self.share_b


def fit_error_model(errors: pd.DataFrame) -> ErrorModel:
    """Fit ``sd(h) = a h^b`` to RMS errors by horizon.

    Args:
        errors: Rows with ``origin``, ``months_ahead``, ``list_error`` (relative)
            and ``share_error`` (fraction).

    Returns:
        An :class:`ErrorModel`.
    """
    by_h = errors.groupby("months_ahead").agg(
        list_rms=("list_error", lambda x: float(np.sqrt(np.mean(np.square(x))))),
        share_rms=("share_error", lambda x: float(np.sqrt(np.mean(np.square(x))))),
    )
    h = by_h.index.to_numpy(float)

    def power_fit(y: Array) -> tuple[float, float]:
        y = np.maximum(y, 1e-6)
        b, log_a = np.polyfit(np.log(h), np.log(y), 1)
        return float(np.exp(log_a)), float(np.clip(b, 0.0, 1.0))

    la, lb = power_fit(by_h["list_rms"].to_numpy())
    sa, sb = power_fit(by_h["share_rms"].to_numpy())
    return ErrorModel(la, lb, sa, sb, int(errors["origin"].nunique()))


def months_ahead(month_ends: pd.DatetimeIndex, origin: pd.Timestamp) -> Array:
    """Whole months from the origin's month to each month end."""
    return np.array(
        [(m.year - origin.year) * 12 + m.month - origin.month for m in month_ends], dtype=float
    )


@dataclass(frozen=True)
class Range:
    """An 80% range around one projection."""

    share_lo: pd.Series
    share_hi: pd.Series
    list_lo: pd.Series
    list_hi: pd.Series
    chance_of_target: float


def range_around(
    projection: pd.DataFrame,
    model: ErrorModel,
    origin: pd.Timestamp,
    deadline: pd.Timestamp,
    target: float,
) -> Range:
    """80% range around a projection, and the chance it reaches the target on time.

    Args:
        projection: Monthly projection with ``within_18w_share`` and ``waiting_list``.
        model: Fitted error model.
        origin: Last month of data (the forecast origin).
        deadline: Month end the target applies to.
        target: Required 18-week share.

    Returns:
        A :class:`Range`.
    """
    idx = projection.index
    h = months_ahead(idx, origin)
    share = projection["within_18w_share"].to_numpy()
    wl = projection["waiting_list"].to_numpy()
    s_sd = model.share_sd(h)
    l_sd = model.list_sd(h)
    h_dl = months_ahead(pd.DatetimeIndex([deadline]), origin)[0]
    at = float(projection.loc[deadline, "within_18w_share"])
    chance = float(1 - norm.cdf((target - at) / model.share_sd(np.array([h_dl]))[0]))
    return Range(
        share_lo=pd.Series(np.clip(share - Z80 * s_sd, 0, 1), index=idx),
        share_hi=pd.Series(np.clip(share + Z80 * s_sd, 0, 1), index=idx),
        list_lo=pd.Series(wl * np.exp(-Z80 * l_sd), index=idx),
        list_hi=pd.Series(wl * np.exp(Z80 * l_sd), index=idx),
        chance_of_target=chance,
    )
