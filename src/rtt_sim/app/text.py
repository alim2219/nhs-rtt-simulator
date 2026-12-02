"""Plain-English wording for results: banners, finding titles and numbers.

Kept separate from layout so the wording can be tested. British English throughout.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Verdict:
    """How a scenario did against the 18-week standard."""

    status: str  # "good", "warning" or "critical"
    icon: str
    headline: str
    detail: str


def millions(x: float) -> str:
    """7_375_866 -> '7.4 million'."""
    return f"{x / 1e6:.1f} million"


def month_name(ts: pd.Timestamp) -> str:
    """Timestamp -> 'March 2029'."""
    return ts.strftime("%B %Y")


def months_between(a: pd.Timestamp, b: pd.Timestamp) -> int:
    """Whole months from ``a`` to ``b``."""
    return (b.year - a.year) * 12 + (b.month - a.month)


def verdict(
    share_at_deadline: float,
    first_hit: pd.Timestamp | None,
    deadline: pd.Timestamp,
    horizon_end: pd.Timestamp,
    target: float,
) -> Verdict:
    """Win/lose framing: does the scenario hit the standard, and when?"""
    if share_at_deadline >= target and first_hit is not None:
        early = months_between(first_hit, deadline)
        when = f"{early} months early" if early > 0 else "just in time"
        return Verdict(
            "good",
            "✓",
            f"Target met: {target:.0%} reached in {month_name(first_hit)}",
            f"That is {when}. {share_at_deadline:.0%} of patients are waiting under 18 weeks "
            f"by the {month_name(deadline)} deadline.",
        )
    if first_hit is not None:
        late = months_between(deadline, first_hit)
        return Verdict(
            "warning",
            "!",
            f"Target missed, then reached {late} months late",
            f"{share_at_deadline:.0%} are waiting under 18 weeks at the {month_name(deadline)} "
            f"deadline. {target:.0%} is reached in {month_name(first_hit)}.",
        )
    return Verdict(
        "critical",
        "✗",
        f"Target missed: {share_at_deadline:.0%} within 18 weeks by {month_name(deadline)}",
        f"The standard is {target:.0%}, and it is not reached by {month_name(horizon_end)} "
        "on these settings.",
    )


def share_title(share_at_deadline: float, first_hit: pd.Timestamp | None, target: float) -> str:
    """Finding-style title for the 18-week panel."""
    if first_hit is not None and share_at_deadline >= target:
        return f"{target:.0%} of patients wait under 18 weeks by {month_name(first_hit)}"
    return f"Only {share_at_deadline:.0%} wait under 18 weeks by March 2029, against {target:.0%}"


def list_title(now: float, at_deadline: float) -> str:
    """Finding-style title for the waiting-list panel."""
    change = at_deadline - now
    if abs(change) < 50_000:
        return f"The waiting list stays at about {millions(at_deadline)} to March 2029"
    verb = "grows" if change > 0 else "falls"
    return f"The waiting list {verb} to {millions(at_deadline)} by March 2029"


def checkpoint_line(share: float, target: float) -> str:
    """One line on the March 2027 interim target."""
    outcome = "met" if share >= target else "missed"
    return f"Interim target ({target:.0%} by March 2027): {outcome}, at {share:.0%}."
