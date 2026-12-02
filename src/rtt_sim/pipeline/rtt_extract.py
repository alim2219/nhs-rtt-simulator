"""Parse NHS England's monthly RTT "full extract" CSVs into national wait-band tables.

Four file layouts exist across 2015 to 2026:

* 2015 to about 2018: a quoted preamble ("SHA & Self Trusts - Provider ...")
  spanning several lines, then a header starting ``Year,Period Name,...`` with
  ``RTT Part Name`` and upper-case part codes (``PART_1A``);
* July 2016 only: the same preamble style, but the function code sits in a column
  called ``Treatment Function Name`` and band columns lack the trailing " 1";
* later files: a plain or quoted header starting ``Period,...`` with
  ``RTT Part Type`` (``Part_1A``), sometimes behind a byte-order mark.

We find the header line by its content rather than its position. Rows for
non-English commissioners (``NONC``) are dropped: NHS England excludes them from
every published output except this CSV, and dropping them reproduces the
published England totals exactly.
"""

from __future__ import annotations

import io
import re
import zipfile
from collections.abc import Mapping
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
_NAME_MONTH = re.compile(r"(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)(\d{2})(?!\d)")
_BAND = re.compile(r"^Gt (\d+) To (\d+) Weeks SUM(?: 1)?$")
_TOP_BAND = re.compile(r"^Gt (\d+) Weeks SUM(?: 1)?$")

PART_CODES = {
    "PART_1A": "completed_admitted",
    "PART_1B": "completed_nonadmitted",
    "PART_2": "incomplete",
    "PART_2A": "incomplete_dta",
    "PART_3": "new_periods",
}
REQUIRED_PARTS = ("PART_1A", "PART_1B", "PART_2")
TOTAL_FUNCTION = "C_999"
NON_ENGLISH_COMMISSIONER = "NONC"


class ExtractFormatError(ValueError):
    """Raised when an extract does not look like any known layout."""


def month_from_filename(name: str) -> date:
    """Read the publication month from a file name such as ``...-Sep26-...zip``.

    Raises:
        ExtractFormatError: If no month token is present.
    """
    match = _NAME_MONTH.search(name)
    if not match:
        raise ExtractFormatError(f"No month in file name {name!r}")
    return date(2000 + int(match.group(2)), _MONTHS.index(match.group(1)) + 1, 1)


def read_extract(path: Path) -> pd.DataFrame:
    """Read one zipped extract into a raw frame with harmonised column names.

    Args:
        path: The downloaded zip.

    Returns:
        Columns ``provider``, ``commissioner``, ``part``, ``function``, the wait-band
        columns (renamed to their lower week bound as strings), ``unknown`` and
        ``total_all``.

    Raises:
        ExtractFormatError: If the header or required columns are missing.
    """
    with zipfile.ZipFile(path) as zf:
        csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if len(csv_names) != 1:
            raise ExtractFormatError(f"{path.name}: expected one CSV, found {csv_names}")
        raw = zf.read(csv_names[0])
    text = raw.decode("utf-8-sig", errors="replace")
    start = _header_offset(text, path.name)
    df = pd.read_csv(io.StringIO(text[start:]), dtype=str, low_memory=False)
    df.columns = [c.strip().strip('"') for c in df.columns]

    part_col = "RTT Part Type" if "RTT Part Type" in df.columns else "RTT Part Name"
    function_col = (
        "Treatment Function Code"
        if "Treatment Function Code" in df.columns
        else "Treatment Function Name"
    )
    rename = {
        "Provider Org Code": "provider",
        "Commissioner Org Code": "commissioner",
        part_col: "part",
        function_col: "function",
        "Patients with unknown clock start date": "unknown",
        "Total All": "total_all",
    }
    missing = [c for c in rename if c not in df.columns]
    if missing:
        raise ExtractFormatError(f"{path.name}: missing columns {missing}")

    bands: dict[str, str] = {}
    for col in df.columns:
        if (m := _BAND.match(col)) or (m := _TOP_BAND.match(col)):
            bands[col] = str(int(m.group(1)))
    tops = [int(v) for c, v in bands.items() if _TOP_BAND.match(c)]
    if len(tops) != 1 or tops[0] not in (52, 104) or len(bands) != tops[0] + 1:
        raise ExtractFormatError(f"{path.name}: unexpected wait bands (top {tops}, n={len(bands)})")

    out = df[list(rename) + list(bands)].rename(columns={**rename, **bands})
    out["part"] = out["part"].str.upper().str.strip()
    out["function"] = out["function"].str.strip()
    out["commissioner"] = out["commissioner"].fillna("UNKNOWN").str.strip()
    num_cols = [*bands.values(), "unknown", "total_all"]
    out[num_cols] = out[num_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    out.attrs["top_band"] = tops[0]
    return out


def _header_offset(text: str, name: str) -> int:
    pos = 0
    for line in text.splitlines(keepends=True):
        if "Treatment Function" in line and "Gt 00 To 01 Weeks" in line:
            return pos
        pos += len(line)
    raise ExtractFormatError(f"{name}: no header line found")


def national_tables(
    raw: pd.DataFrame, month: date, provider_types: Mapping[str, str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate one month's raw extract to national tables.

    Args:
        raw: Output of :func:`read_extract`.
        month: The data month.
        provider_types: Provider code to ``"nhs"``, ``"independent"`` or ``"other"``.
            Codes starting with ``R`` (NHS trusts) default to ``"nhs"``; any other
            code missing from the map is ``"other"``.

    Returns:
        ``(bands, totals)``. ``bands`` has one row per part and wait band (new RTT
        periods have no bands and are excluded); the top band is the open-ended
        52+ or 104+ band. ``totals`` has one row per part and provider type.

    Raises:
        ExtractFormatError: If any wait-band totals fail to add up.
    """
    top = raw.attrs["top_band"]
    band_cols = [str(i) for i in range(top + 1)]
    sel = raw[
        (raw["function"] == TOTAL_FUNCTION) & (raw["commissioner"] != NON_ENGLISH_COMMISSIONER)
    ]
    sel = sel[sel["part"].isin(PART_CODES)]

    grouped = sel.groupby("part")[[*band_cols, "unknown", "total_all"]].sum()
    # The 2015-16 extracts carry only parts 1A, 1B and 2; DTA and new periods came later.
    for part in REQUIRED_PARTS:
        if part not in grouped.index:
            raise ExtractFormatError(f"{month}: part {part} missing")
    for part in ("PART_1A", "PART_1B", "PART_2", "PART_2A"):
        if part not in grouped.index:
            continue
        g = grouped.loc[part]
        if abs(g[band_cols].sum() + g["unknown"] - g["total_all"]) > 0.5:
            raise ExtractFormatError(f"{month} {part}: bands + unknown != total")

    band_rows = []
    for part, name in PART_CODES.items():
        if name == "new_periods" or part not in grouped.index:
            continue
        counts = grouped.loc[part, band_cols].to_numpy(dtype=float)
        band_rows.append(
            pd.DataFrame(
                {
                    "month": pd.Timestamp(month),
                    "part": name,
                    "band": np.arange(top + 1),
                    "top_band_open": np.arange(top + 1) == top,
                    "count": counts,
                }
            )
        )
    bands = pd.concat(band_rows, ignore_index=True)

    ptype = (
        sel["provider"]
        .str.strip()
        .map(lambda c: provider_types.get(c, "nhs" if c.startswith("R") else "other"))
    )
    totals = (
        sel.copy()
        .assign(provider_type=ptype, part=sel["part"].map(PART_CODES))
        .groupby(["part", "provider_type"])[["total_all", "unknown"]]
        .sum()
        .reset_index()
        .rename(columns={"total_all": "count", "unknown": "unknown_clock_start"})
    )
    totals.insert(0, "month", pd.Timestamp(month))
    return bands, totals


def provider_codes(raw: pd.DataFrame) -> set[str]:
    """Distinct provider codes in one extract (for provider-type lookups)."""
    return set(raw["provider"].dropna().str.strip())
