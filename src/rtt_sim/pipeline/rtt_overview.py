"""Parse NHS England's "RTT Overview Timeseries" workbook into tidy monthly flows."""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

from rtt_sim.pipeline.schemas import NationalFlows

SHEET = "Full Time Series"
_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
_TEXT_MONTH = re.compile(r"([A-Z][a-z]{2})-(\d{2})")

#: (group header, sub-header) in the workbook -> our column name.
COLUMNS: dict[tuple[str, str], str] = {
    (
        "Incomplete RTT pathways",
        "Total waiting (mil) with estimates for missing data",
    ): "waiting_list",
    ("Incomplete RTT pathways", "Total waiting (mil)"): "waiting_list_reported",
    (
        "Incomplete RTT pathways",
        "% within 18 weeks with estimates for missing data",
    ): "within_18w_share",
    ("Incomplete RTT pathways", "% within 18 weeks"): "within_18w_share_reported",
    ("Incomplete RTT pathways", "No. > 52 weeks with estimates for missing data"): "over_52w",
    ("Incomplete RTT pathways", "No. > 65 weeks with estimates for missing data"): "over_65w",
    ("Incomplete RTT pathways", "No. > 78 weeks with estimates for missing data"): "over_78w",
    ("Incomplete RTT pathways", "No. > 104 weeks with estimates for missing data"): "over_104w",
    ("Incomplete RTT pathways", "Median wait (weeks)"): "median_wait_weeks",
    ("Incomplete RTT pathways", "92nd percentile (weeks)"): "p92_wait_weeks",
    ("New RTT periods", "No. of new RTT periods with estimates for missing data"): "clock_starts",
    (
        "Completed admitted (unadjusted) RTT pathways",
        "No. of pathways (all) with estimates for missing data",
    ): "completed_admitted",
    (
        "Completed non-admitted RTT pathways",
        "No. of pathways (all) with estimates for missing data",
    ): "completed_nonadmitted",
    (
        "Derived unreported completed pathways and removals",
        "Total unreported completed pathways and removals with estimates",
    ): "unreported_removals",
}


def _clean(value: object) -> str:
    return " ".join(str(value).split()) if value is not None else ""


def _to_month(value: object) -> pd.Timestamp | None:
    """Turn a month cell into a timestamp. One cell is text: ``'* Feb-24'``."""
    if isinstance(value, datetime):
        return pd.Timestamp(value.year, value.month, 1)
    if isinstance(value, str):
        match = _TEXT_MONTH.search(value)
        if match:
            return pd.Timestamp(2000 + int(match.group(2)), _MONTHS.index(match.group(1)) + 1, 1)
    return None


def _to_float(value: object) -> float:
    if isinstance(value, int | float) and not isinstance(value, bool):
        return float(value)
    return np.nan


def parse_overview(path: Path) -> pd.DataFrame:
    """Read the time series workbook and return validated monthly national flows.

    Columns are located by their header text, not position, so a reordered
    workbook still parses and a renamed column fails loudly.

    Args:
        path: The downloaded ``.xlsx`` file.

    Returns:
        A frame matching :class:`NationalFlows`, one row per month with data.

    Raises:
        ValueError: If the header row or any required column is missing.
    """
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    rows = list(workbook[SHEET].iter_rows(values_only=True))
    header_idx = next(
        (i for i, r in enumerate(rows) if "Year" in map(_clean, r) and "Month" in map(_clean, r)),
        None,
    )
    if header_idx is None:
        raise ValueError(f"No header row with 'Year' and 'Month' in {path.name}")
    groups, subs = rows[header_idx], rows[header_idx + 1]
    month_col = [_clean(v) for v in groups].index("Month")

    positions: dict[str, int] = {}
    current = ""
    for i, (group, sub) in enumerate(zip(groups, subs, strict=False)):
        if group is not None:
            current = _clean(group)
        key = (current, _clean(sub))
        if key in COLUMNS and COLUMNS[key] not in positions:
            positions[COLUMNS[key]] = i
    missing = sorted(set(COLUMNS.values()) - set(positions))
    if missing:
        raise ValueError(f"Columns not found in {path.name}: {missing}")

    records = []
    for row in rows[header_idx + 2 :]:
        month = _to_month(row[month_col]) if month_col < len(row) else None
        if month is None:
            continue
        record: dict[str, object] = {"month": month}
        record.update({name: _to_float(row[i]) for name, i in positions.items()})
        records.append(record)

    df = pd.DataFrame.from_records(records)
    # Placeholder rows for future months carry no waiting list figure.
    df = df[df["waiting_list"].notna() & df["waiting_list_reported"].notna()]
    df = df.sort_values("month").reset_index(drop=True)
    return NationalFlows.validate(df)
