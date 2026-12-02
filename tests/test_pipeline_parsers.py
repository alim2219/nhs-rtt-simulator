"""Parser tests on small synthetic files that mimic each NHS England layout."""

from __future__ import annotations

import io
import zipfile
from datetime import date, datetime
from pathlib import Path

import openpyxl
import pandas as pd
import pandera.errors
import pytest

from rtt_sim.pipeline.discover import Link, full_csv_links, overview_link, parse_links
from rtt_sim.pipeline.rtt_extract import (
    ExtractFormatError,
    month_from_filename,
    national_tables,
    read_extract,
)
from rtt_sim.pipeline.rtt_overview import COLUMNS, parse_overview

# --------------------------------------------------------------------------- time series


def _write_overview(
    path: Path,
    months: list[object],
    lists: list[float],
    starts: list[float],
    adm: list[float],
    non: list[float],
    unrep: list[float],
) -> None:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Full Time Series"
    ws.append(["Title: Referral to Treatment (RTT) Waiting Times, England"])
    ws.append([])
    groups: list[object] = ["Year", "Month"]
    subs: list[object] = [None, None]
    last = None
    for group, sub in COLUMNS:
        groups.append(group if group != last else None)
        subs.append(sub)
        last = group
    ws.append(groups)
    ws.append(subs)
    names = list(COLUMNS.values())
    for i, month in enumerate(months):
        values = {
            "waiting_list": lists[i],
            "waiting_list_reported": lists[i] * 0.99,
            "within_18w_share": 0.6,
            "within_18w_share_reported": 0.61,
            "over_52w": 100.0,
            "over_65w": 10.0,
            "over_78w": 1.0,
            "over_104w": 0.0,
            "median_wait_weeks": 12.0,
            "p92_wait_weeks": 38.0,
            "clock_starts": starts[i],
            "completed_admitted": adm[i],
            "completed_nonadmitted": non[i],
            "unreported_removals": unrep[i],
        }
        ws.append([None, month, *[values[n] for n in names]])
    ws.append([None, datetime(2027, 3, 1), *["-"] * len(names)])  # future placeholder
    ws.append(["1. Median and percentile times are calculated from aggregate data."])
    wb.save(path)


def test_overview_parses_text_month_and_drops_placeholders(tmp_path: Path) -> None:
    path = tmp_path / "overview.xlsx"
    # List moves by exactly starts - stops - unreported each month.
    _write_overview(
        path,
        months=[datetime(2024, 1, 1), "* Feb-24", datetime(2024, 3, 1)],
        lists=[1000.0, 1010.0, 1005.0],
        starts=[100.0, 100.0, 95.0],
        adm=[20.0, 20.0, 20.0],
        non=[60.0, 60.0, 60.0],
        unrep=[5.0, 10.0, 20.0],
    )
    df = parse_overview(path)
    assert list(df["month"]) == list(pd.to_datetime(["2024-01-01", "2024-02-01", "2024-03-01"]))
    assert df["waiting_list"].tolist() == [1000.0, 1010.0, 1005.0]


def test_overview_fails_loudly_when_flows_do_not_balance(tmp_path: Path) -> None:
    path = tmp_path / "overview.xlsx"
    _write_overview(
        path,
        months=[datetime(2024, 1, 1), datetime(2024, 2, 1)],
        lists=[1000.0, 1500.0],  # +500 with flows of only +15
        starts=[100.0, 100.0],
        adm=[20.0, 20.0],
        non=[60.0, 60.0],
        unrep=[5.0, 5.0],
    )
    with pytest.raises(pandera.errors.SchemaError, match="flow_identity"):
        parse_overview(path)


def test_overview_fails_loudly_when_a_month_is_missing(tmp_path: Path) -> None:
    path = tmp_path / "overview.xlsx"
    _write_overview(
        path,
        months=[datetime(2024, 1, 1), datetime(2024, 3, 1)],
        lists=[1000.0, 1015.0],
        starts=[100.0, 100.0],
        adm=[20.0, 20.0],
        non=[60.0, 60.0],
        unrep=[5.0, 5.0],
    )
    with pytest.raises(pandera.errors.SchemaError, match="contiguous"):
        parse_overview(path)


# --------------------------------------------------------------------------- extracts


def _band_header(top: int) -> list[str]:
    return [f"Gt {i:02d} To {i + 1:02d} Weeks SUM 1" for i in range(top)] + [
        f"Gt {top} Weeks SUM 1"
    ]


def _modern_csv(rows: list[dict], top: int = 104) -> str:
    cols = [
        "Period",
        "Provider Org Code",
        "Commissioner Org Code",
        "RTT Part Type",
        "Treatment Function Code",
        *_band_header(top),
        "Total",
        "Patients with unknown clock start date",
        "Total All",
    ]
    out = io.StringIO()
    pd.DataFrame(rows, columns=cols).fillna(0).to_csv(out, index=False)
    return out.getvalue()


def _row(
    provider: str,
    commissioner: str,
    part: str,
    bands: dict[int, int],
    unknown: int = 0,
    top: int = 104,
    function: str = "C_999",
) -> dict:
    row = {
        "Period": "RTT-September-2026",
        "Provider Org Code": provider,
        "Commissioner Org Code": commissioner,
        "RTT Part Type": part,
        "Treatment Function Code": function,
    }
    header = _band_header(top)
    for i, n in bands.items():
        row[header[i]] = n
    total = sum(bands.values())
    row.update(
        {
            "Total": total,
            "Patients with unknown clock start date": unknown,
            "Total All": total + unknown,
        }
    )
    return row


def _zip(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("extract.csv", text)
    return path


def _standard_rows(top: int = 104) -> list[dict]:
    return [
        _row("RAJ", "15N", "Part_2", {0: 50, 10: 30, 20: 20}, top=top),
        _row("NT204", "15N", "Part_2", {1: 10}, top=top),
        _row("RAJ", "NONC", "Part_2", {0: 999}, top=top),  # non-English commissioner
        _row("RAJ", "15N", "Part_2", {0: 7}, top=top, function="C_100"),  # specialty row
        _row("RAJ", "15N", "Part_2A", {5: 4}, top=top),
        _row("RAJ", "15N", "Part_1A", {3: 6}, unknown=1, top=top),
        _row("NT204", "15N", "Part_1B", {top: 2}, top=top),
        _row("RAJ", "15N", "Part_3", {}, top=top),
    ]


def test_extract_excludes_nonc_and_specialty_rows(tmp_path: Path) -> None:
    path = _zip(tmp_path, "Full-CSV-data-file-Sep26-ZIP-3M-x.zip", _modern_csv(_standard_rows()))
    raw = read_extract(path)
    bands, totals = national_tables(raw, date(2026, 9, 1), {"NT204": "independent"})
    inc = bands[bands["part"] == "incomplete"].set_index("band")["count"]
    assert inc.sum() == 110  # 100 (RAJ) + 10 (NT204); NONC and C_100 excluded
    assert inc[0] == 50 and inc[1] == 10
    assert bands.loc[bands["band"] == 104, "top_band_open"].all()
    t = totals.set_index(["part", "provider_type"])["count"]
    assert t[("incomplete", "independent")] == 10
    assert t[("completed_admitted", "nhs")] == 7  # 6 known + 1 unknown clock start


def test_extract_handles_old_preamble_layout(tmp_path: Path) -> None:
    modern = _modern_csv(_standard_rows(top=52), top=52)
    old = (
        modern.replace("RTT Part Type", "RTT Part Name")
        .replace("Part_", "PART_")
        .replace("Period,", "Period Name,", 1)
    )
    preamble = '"SHA & Self Trusts - Provider,\r\n\r\nDate/Time: 31-AUG-16",,,\r\n,,,\r\n'
    path = _zip(tmp_path, "18wksRTT-Monthly-EXTRACTS-Dec15-revised.zip", preamble + old)
    raw = read_extract(path)
    assert raw.attrs["top_band"] == 52
    bands, _ = national_tables(raw, date(2015, 12, 1), {})
    assert bands["band"].max() == 52
    assert bands[bands["part"] == "incomplete"]["count"].sum() == 110


def test_extract_handles_july_2016_layout(tmp_path: Path) -> None:
    # Function codes sit under "Treatment Function Name"; bands lack the trailing " 1".
    modern = _modern_csv(_standard_rows(top=52), top=52)
    old = modern.replace("Treatment Function Code", "Treatment Function Name").replace(
        " Weeks SUM 1", " Weeks SUM"
    )
    path = _zip(tmp_path, "Full-CSV-data-file-Jul16-revised-ZIP-2977K.zip", old)
    bands, _ = national_tables(read_extract(path), date(2016, 7, 1), {})
    assert bands[bands["part"] == "incomplete"]["count"].sum() == 110


def test_extract_rejects_unexpected_bands(tmp_path: Path) -> None:
    text = _modern_csv(_standard_rows()).replace("Gt 104 Weeks SUM 1", "Gt 105 Weeks SUM 1")
    with pytest.raises(ExtractFormatError, match="wait bands"):
        read_extract(_zip(tmp_path, "Full-CSV-data-file-Sep26.zip", text))


def test_extract_rejects_missing_required_part(tmp_path: Path) -> None:
    rows = [r for r in _standard_rows() if r["RTT Part Type"] != "Part_1A"]
    raw = read_extract(_zip(tmp_path, "Full-CSV-data-file-Sep26.zip", _modern_csv(rows)))
    with pytest.raises(ExtractFormatError, match="PART_1A"):
        national_tables(raw, date(2026, 9, 1), {})


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("Full-CSV-data-file-Sep26-ZIP-3M-ojyW5x.zip", date(2026, 9, 1)),
        ("18wksRTT-Monthly-EXTRACTS-Dec15-revised.zip", date(2015, 12, 1)),
        ("Full-CSV-data-file-Apr22-revised-ZIP-4253.zip", date(2022, 4, 1)),
    ],
)
def test_month_from_filename(name: str, expected: date) -> None:
    assert month_from_filename(name) == expected


# --------------------------------------------------------------------------- discovery


def test_discovery_prefers_revised_files_and_finds_overview() -> None:
    base = "https://x/Full-CSV-data-file-"
    html = "\n".join(
        [
            f'<a href="{base}Apr19-ZIP-1K.zip">Full CSV data file Apr19 (ZIP, 1K)</a>',
            f'<a href="{base}Apr19-ZIP-2K-revised.zip">'
            "Full CSV data file Apr19 (ZIP, 2K) revised</a>",
            f'<a href="{base}May19-ZIP-3K.zip">Full CSV data file May19 (ZIP, 3K)</a>',
            '<a href="https://x/notes.pdf">Full CSV data file guidance</a>',
            '<a href="https://x/RTT-Overview.xlsx">RTT Overview Timeseries Including Estimates'
            " for Missing Trusts Sep26 (XLS, 140K)</a>",
        ]
    )
    links = parse_links(html)
    found = full_csv_links(links)
    assert found == {
        date(2019, 4, 1): "https://x/Full-CSV-data-file-Apr19-ZIP-2K-revised.zip",
        date(2019, 5, 1): "https://x/Full-CSV-data-file-May19-ZIP-3K.zip",
    }
    assert overview_link(links) == "https://x/RTT-Overview.xlsx"
    assert overview_link([Link("https://x/a.xlsx", "Something else")]) is None
