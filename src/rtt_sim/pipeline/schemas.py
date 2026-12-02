"""Pandera schemas for every processed table. Bad data fails loudly here.

Each schema encodes what we verified about the source by hand in Phase 1, so a
change in NHS England's files (a renamed column, a missing month, a broken flow
identity) stops the pipeline rather than quietly changing the model.
"""

from __future__ import annotations

import pandas as pd
import pandera.pandas as pa
from pandera.typing import Series

from rtt_sim.config import N_BANDS

PARTS = ("incomplete", "incomplete_dta", "completed_admitted", "completed_nonadmitted")


def _contiguous_months(s: pd.Series) -> bool:
    months = pd.DatetimeIndex(s).to_period("M")
    return bool(
        len(months) == 0
        or (months.sort_values() == pd.period_range(months.min(), months.max(), freq="M")).all()
    )


class NationalFlows(pa.DataFrameModel):
    """Monthly national stocks and flows from the RTT time series (with estimates)."""

    month: Series[pd.Timestamp] = pa.Field(unique=True)
    waiting_list: Series[float] = pa.Field(gt=0)
    waiting_list_reported: Series[float] = pa.Field(gt=0)
    within_18w_share: Series[float] = pa.Field(ge=0, le=1)
    within_18w_share_reported: Series[float] = pa.Field(ge=0, le=1)
    over_52w: Series[float] = pa.Field(ge=0, nullable=True)
    over_65w: Series[float] = pa.Field(ge=0, nullable=True)
    over_78w: Series[float] = pa.Field(ge=0, nullable=True)
    over_104w: Series[float] = pa.Field(ge=0, nullable=True)
    median_wait_weeks: Series[float] = pa.Field(ge=0, nullable=True)
    p92_wait_weeks: Series[float] = pa.Field(ge=0, nullable=True)
    clock_starts: Series[float] = pa.Field(ge=0, nullable=True)
    completed_admitted: Series[float] = pa.Field(ge=0, nullable=True)
    completed_nonadmitted: Series[float] = pa.Field(ge=0, nullable=True)
    unreported_removals: Series[float] = pa.Field(nullable=True)

    class Config:
        strict = True
        coerce = True

    @pa.dataframe_check
    def months_are_contiguous(cls, df: pd.DataFrame) -> bool:
        """No month may be missing (the February 2024 label once caused this)."""
        return _contiguous_months(df["month"])

    @pa.dataframe_check
    def flow_identity_holds(cls, df: pd.DataFrame) -> bool:
        """List change = clock starts - clock stops - unreported removals, to within one pathway."""
        d = df.sort_values("month").reset_index(drop=True)
        has_flows = d["clock_starts"].notna() & d["clock_starts"].shift(1).notna()
        change = d["waiting_list"].diff()
        flows = (
            d["clock_starts"]
            - d["completed_admitted"]
            - d["completed_nonadmitted"]
            - d["unreported_removals"]
        )
        return bool(((change - flows).abs()[has_flows] <= 1.0).all())


def wait_band_schema() -> pa.DataFrameSchema:
    """National wait-band distributions: one row per month, part and band."""
    return pa.DataFrameSchema(
        {
            "month": pa.Column("datetime64[ns]"),
            "part": pa.Column(str, pa.Check.isin(PARTS)),
            "band": pa.Column(int, pa.Check.in_range(0, N_BANDS - 1)),
            "top_band_open": pa.Column(bool),
            "count": pa.Column(float, pa.Check.ge(0)),
        },
        unique=["month", "part", "band"],
        strict=True,
        coerce=True,
    )


def extract_totals_schema() -> pa.DataFrameSchema:
    """Monthly national totals from the full extract, by part and provider type."""
    return pa.DataFrameSchema(
        {
            "month": pa.Column("datetime64[ns]"),
            "part": pa.Column(str, pa.Check.isin((*PARTS, "new_periods"))),
            "provider_type": pa.Column(str, pa.Check.isin(("nhs", "independent", "other"))),
            "count": pa.Column(float, pa.Check.ge(0)),
            "unknown_clock_start": pa.Column(float, pa.Check.ge(0)),
        },
        unique=["month", "part", "provider_type"],
        strict=True,
        coerce=True,
    )


def calendar_schema() -> pa.DataFrameSchema:
    """Daily calendar: weekends, bank holidays and strike days."""
    return pa.DataFrameSchema(
        {
            "date": pa.Column("datetime64[ns]", unique=True),
            "is_weekend": pa.Column(bool),
            "is_bank_holiday": pa.Column(bool),
            "bank_holiday_source": pa.Column(str, pa.Check.isin(("gov.uk", "rules", "none"))),
            "is_strike_day": pa.Column(bool),
            "rescheduled": pa.Column(float, pa.Check.ge(0)),
        },
        checks=pa.Check(
            lambda df: df["date"].diff().dropna().eq(pd.Timedelta(days=1)).all(),
            error="calendar must have one row per day with no gaps",
        ),
        strict=True,
        coerce=True,
    )
