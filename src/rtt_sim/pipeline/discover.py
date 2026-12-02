"""Find NHS England RTT file links by reading the financial-year pages.

The statistics site has no API and its file names end in a random suffix, so we
read each year page and pick links by their visible text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from html.parser import HTMLParser

from rtt_sim.pipeline.fetch import get_text

BASE = "https://www.england.nhs.uk/statistics/statistical-work-areas/rtt-waiting-times"
MONTHS = {
    m: i
    for i, m in enumerate(
        ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
        start=1,
    )
}
FULL_CSV_TEXT = re.compile(r"Full CSV data file\s+([A-Z][a-z]{2})\s?(\d{2})", re.IGNORECASE)
OVERVIEW_TEXT = "RTT Overview Timeseries Including Estimates for Missing Trusts"


@dataclass(frozen=True)
class Link:
    """An anchor on a page: its target and visible text."""

    href: str
    text: str


class _AnchorParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[Link] = []
        self._href: str | None = None
        self._text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "a":
            self._href = dict(attrs).get("href")
            self._text = []

    def handle_data(self, data: str) -> None:
        if self._href is not None:
            self._text.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._href is not None:
            text = " ".join("".join(self._text).split())
            self.links.append(Link(self._href, text))
            self._href = None


def parse_links(html: str) -> list[Link]:
    """Return every anchor on a page."""
    parser = _AnchorParser()
    parser.feed(html)
    return parser.links


def year_page_url(fy_start: int) -> str:
    """URL of the RTT data page for the financial year starting in April ``fy_start``."""
    return f"{BASE}/rtt-data-{fy_start}-{(fy_start + 1) % 100:02d}/"


def full_csv_links(links: list[Link]) -> dict[date, str]:
    """Map each month to its full-extract zip, preferring a revised file.

    Args:
        links: Anchors from one year page.

    Returns:
        Month (first day) to URL.
    """
    found: dict[date, tuple[bool, str]] = {}
    for link in links:
        match = FULL_CSV_TEXT.search(link.text)
        if not match or not link.href.lower().endswith(".zip"):
            continue
        month = date(2000 + int(match.group(2)), MONTHS[match.group(1).title()], 1)
        revised = "revised" in link.text.lower() or "revised" in link.href.lower()
        if month not in found or (revised and not found[month][0]):
            found[month] = (revised, link.href)
    return {m: href for m, (_, href) in found.items()}


def overview_link(links: list[Link]) -> str | None:
    """Return the national time series link on a year page, if present."""
    for link in links:
        if link.text.startswith(OVERVIEW_TEXT) and link.href.lower().endswith((".xlsx", ".xls")):
            return link.href
    return None


def discover(first_fy: int, last_fy: int) -> tuple[dict[date, str], str]:
    """Read year pages and return every full-extract link plus the latest time series.

    Args:
        first_fy: First financial year (April start year) to read.
        last_fy: Latest financial year to read.

    Returns:
        Month-to-URL map for full extracts, and the newest time series URL.

    Raises:
        RuntimeError: If no time series link is found on the latest two pages.
    """
    extracts: dict[date, str] = {}
    overview: str | None = None
    for fy in range(last_fy, first_fy - 1, -1):
        links = parse_links(get_text(year_page_url(fy)))
        for month, href in full_csv_links(links).items():
            extracts.setdefault(month, href)
        if overview is None and fy >= last_fy - 1:
            overview = overview_link(links)
    if overview is None:
        raise RuntimeError("No 'RTT Overview Timeseries' link found on the latest year pages")
    return extracts, overview
