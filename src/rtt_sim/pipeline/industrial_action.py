"""Load the industrial action calendar from ``config/industrial_action.yaml``.

Each round lists its staff group, the calendar days on which action began at
07:00, the rescheduled-activity figure where NHS England published one, and the
source URL. The file is compiled by hand from NHS England pages (SOURCES.md,
section 4) because no single machine-readable list exists.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import yaml

from rtt_sim.config import CONFIG_DIR

CONFIG_PATH = CONFIG_DIR / "industrial_action.yaml"


@dataclass(frozen=True)
class Round:
    """One round of industrial action."""

    id: str
    group: str
    scope: str
    start: date
    end: date
    rescheduled: int | None
    source: str
    data: str | None = None

    @property
    def days(self) -> list[date]:
        """Calendar days of action (each running from 07:00 that day)."""
        return [self.start + timedelta(days=i) for i in range((self.end - self.start).days + 1)]


def load_rounds(path: Path = CONFIG_PATH) -> list[Round]:
    """Read and validate every round.

    Raises:
        ValueError: If a round is malformed, ends before it starts, or lacks a source.
    """
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    rounds = []
    for item in raw.get("rounds", []):
        r = Round(
            id=str(item["id"]),
            group=str(item["group"]),
            scope=str(item.get("scope", "national")),
            start=_as_date(item["start"]),
            end=_as_date(item["end"]),
            rescheduled=None if item.get("rescheduled") is None else int(item["rescheduled"]),
            source=str(item["source"]),
            data=item.get("data"),
        )
        if r.scope not in {"national", "local"}:
            raise ValueError(f"Round {r.id} has unknown scope {r.scope!r}")
        if r.end < r.start:
            raise ValueError(f"Round {r.id} ends before it starts")
        if not r.source.startswith("https://"):
            raise ValueError(f"Round {r.id} has no https source URL")
        rounds.append(r)
    ids = [r.id for r in rounds]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate round ids in industrial_action.yaml")
    return sorted(rounds, key=lambda r: r.start)


def _as_date(value: object) -> date:
    return value if isinstance(value, date) else date.fromisoformat(str(value))


def strike_days(rounds: list[Round], scope: str = "national") -> set[date]:
    """Union of days of action for rounds of the given scope. Overlaps count once."""
    return {d for r in rounds if r.scope == scope for d in r.days}


def daily_rescheduled(rounds: list[Round]) -> pd.Series:
    """Rescheduled activity per day, spreading each round's total evenly over its days.

    This is the strike-intensity measure used in calibration: it weights a
    six-day national doctors' strike far above a one-day local dispute.
    """
    rows: dict[date, float] = {}
    for r in rounds:
        if r.rescheduled is None:
            continue
        per_day = r.rescheduled / len(r.days)
        for d in r.days:
            rows[d] = rows.get(d, 0.0) + per_day
    s = pd.Series(rows, dtype=float).sort_index()
    s.index = pd.DatetimeIndex(s.index)
    return s


def rounds_frame(rounds: list[Round]) -> pd.DataFrame:
    """Rounds as a table for the processed data folder."""
    return pd.DataFrame(
        [
            {
                "id": r.id,
                "group": r.group,
                "scope": r.scope,
                "start": pd.Timestamp(r.start),
                "end": pd.Timestamp(r.end),
                "days": len(r.days),
                "rescheduled": r.rescheduled,
                "source": r.source,
                "data": r.data,
            }
            for r in rounds
        ]
    )
