"""Build every processed dataset: ``uv run python -m rtt_sim.pipeline all``.

``refresh`` downloads and parses the data; ``calibrate`` fits the model and runs
the backtests; ``all`` does both.

Steps:
    1. Find and download the RTT time series and every monthly full extract.
    2. Parse the time series into national monthly flows.
    3. Parse each extract (cached per file), classify providers via ODS, and build
       national wait-band distributions and provider-type totals.
    4. Build the daily calendar (bank holidays and strike days).
    5. Cross-check the sources against each other and write parquet.
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import date

import pandas as pd

from rtt_sim.config import FIRST_FLOW_MONTH, PROCESSED_DIR, RAW_DIR
from rtt_sim.pipeline import calendar, discover, fetch, industrial_action, providers, rtt_extract
from rtt_sim.pipeline.rtt_overview import parse_overview
from rtt_sim.pipeline.schemas import extract_totals_schema, wait_band_schema

log = logging.getLogger("rtt_sim.pipeline")
PARSED_DIR = RAW_DIR / "rtt_extracts_parsed"
CALENDAR_START = date(2015, 1, 1)
CALENDAR_END = date(2031, 12, 31)


def _latest_fy(today: date) -> int:
    return today.year if today.month >= 4 else today.year - 1


def _parsed_extract(month: date, url: str) -> pd.DataFrame:
    """Return the national subset of one extract, parsing it only once."""
    cache = PARSED_DIR / f"{month:%Y-%m}.parquet"
    path = fetch.download(url, "rtt_extracts")
    if cache.exists() and cache.stat().st_mtime >= path.stat().st_mtime:
        sub = pd.read_parquet(cache)
    else:
        raw = rtt_extract.read_extract(path)
        sub = raw[raw["function"] == rtt_extract.TOTAL_FUNCTION].reset_index(drop=True)
        PARSED_DIR.mkdir(parents=True, exist_ok=True)
        sub.to_parquet(cache, index=False)
    sub.attrs["top_band"] = sum(c.isdigit() for c in sub.columns) - 1
    return sub


def refresh() -> None:
    """Run the full pipeline and write every processed table."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    log.info("Discovering RTT files")
    extracts, overview_url = discover.discover(FIRST_FLOW_MONTH.year, _latest_fy(date.today()))
    extracts = {m: u for m, u in extracts.items() if m >= FIRST_FLOW_MONTH}

    log.info("Parsing the national time series")
    flows = parse_overview(fetch.download(overview_url, "rtt_overview"))
    flows.to_parquet(PROCESSED_DIR / "national_flows.parquet", index=False)

    log.info("Parsing %d monthly extracts", len(extracts))
    subsets = {m: _parsed_extract(m, u) for m, u in sorted(extracts.items())}
    codes = set().union(*(rtt_extract.provider_codes(s) for s in subsets.values()))
    log.info("Classifying %d providers via ODS", len(codes))
    types = providers.provider_types(codes)
    pd.DataFrame(sorted(types.items()), columns=["provider", "provider_type"]).to_parquet(
        PROCESSED_DIR / "provider_types.parquet", index=False
    )

    band_frames, total_frames = [], []
    for month, sub in subsets.items():
        bands, totals = rtt_extract.national_tables(sub, month, types)
        band_frames.append(bands)
        total_frames.append(totals)
    bands = wait_band_schema().validate(pd.concat(band_frames, ignore_index=True))
    totals = extract_totals_schema().validate(pd.concat(total_frames, ignore_index=True))
    bands.to_parquet(PROCESSED_DIR / "wait_bands.parquet", index=False)
    totals.to_parquet(PROCESSED_DIR / "extract_totals.parquet", index=False)

    log.info("Building the calendar")
    feed = fetch.download(calendar.GOVUK_URL, "calendar", force=True)
    rounds = industrial_action.load_rounds()
    cal = calendar.build_calendar(
        CALENDAR_START,
        CALENDAR_END,
        calendar.govuk_bank_holidays(feed),
        industrial_action.strike_days(rounds),
        industrial_action.daily_rescheduled(rounds),
    )
    cal.to_parquet(PROCESSED_DIR / "calendar.parquet", index=False)
    industrial_action.rounds_frame(rounds).to_parquet(
        PROCESSED_DIR / "industrial_action.parquet", index=False
    )

    log.info("Cross-checking sources")
    report = reconcile(flows, bands)
    report.to_parquet(PROCESSED_DIR / "reconciliation.parquet", index=False)
    worst = report["list_gap_share"].abs().max()
    log.info(
        "Extract vs headline list: worst gap %.4f%%, exact in %d of %d months",
        100 * worst,
        int((report["list_gap"].abs() < 0.5).sum()),
        len(report),
    )
    if worst > 0.005:
        raise RuntimeError(f"Extract and headline disagree by {worst:.2%}; investigate before use")


def reconcile(flows: pd.DataFrame, bands: pd.DataFrame) -> pd.DataFrame:
    """Compare national extract totals with the published (reported-basis) headline.

    Args:
        flows: National flows from the time series.
        bands: National wait bands from the extracts.

    Returns:
        One row per month with both totals, the gap and both 18-week shares.
    """
    inc = bands[bands["part"] == "incomplete"]
    ext = inc.groupby("month")["count"].sum().rename("extract_list")
    within = inc[inc["band"] < 18].groupby("month")["count"].sum()
    out = flows.set_index("month")[["waiting_list_reported", "within_18w_share_reported"]].join(
        ext, how="inner"
    )
    out["extract_within_18w_share"] = within.reindex(out.index) / out["extract_list"]
    out["list_gap"] = out["extract_list"] - out["waiting_list_reported"]
    out["list_gap_share"] = out["list_gap"] / out["waiting_list_reported"]
    return out.reset_index()


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(prog="python -m rtt_sim.pipeline")
    parser.add_argument("command", choices=["refresh", "calibrate", "all"])
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if args.command in ("refresh", "all"):
        refresh()
    if args.command in ("calibrate", "all"):
        from rtt_sim.pipeline.model_build import build_model

        build_model()
    return 0


if __name__ == "__main__":
    sys.exit(main())
