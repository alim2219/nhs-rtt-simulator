"""Find the smallest lever setting that reaches the 18-week target on time.

The search evaluates a grid of candidates in one vectorised batch, finds where
the 18-week share at the deadline first crosses the target, then refines inside
that bracket with a second batch. It relies on the share at the deadline rising
with the lever, which is checked on every grid (and property-tested for capacity).
Pure functions, no I/O.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from rtt_sim.analysis.scenario import Context, Levers, first_month_reaching, project, share_at

#: Levers the solver may move, and whether more of the lever should help.
SOLVABLE = (
    "capacity_growth",
    "productivity_growth",
    "independent_sector_change",
    "prioritisation",
)

#: Search range for each solvable lever, in model units.
SEARCH_RANGES = {
    "capacity_growth": (-0.05, 0.30),
    "productivity_growth": (-0.02, 0.30),
    "independent_sector_change": (-0.5, 5.0),
    "prioritisation": (0.0, 1.0),
}


@dataclass(frozen=True)
class SolverResult:
    """Outcome of a target search."""

    lever: str
    value: float | None  # smallest value reaching the target, None if unreachable
    reachable: bool
    share_at_deadline: float  # at ``value``, or at the top of the range if unreachable
    best_value: float  # the value used for ``share_at_deadline``
    first_hit: pd.Timestamp | None
    monotonic: bool


def _shares(
    ctx: Context, base: Levers, lever: str, values: np.ndarray, deadline: pd.Timestamp
) -> tuple[np.ndarray, list[Levers]]:
    levers = [base.with_(**{lever: float(v)}) for v in values]
    return share_at(project(ctx, levers), deadline), levers


def solve(
    ctx: Context,
    base: Levers,
    lever: str,
    target: float,
    deadline: pd.Timestamp,
    lo: float,
    hi: float,
    grid: int = 33,
) -> SolverResult:
    """Smallest value of ``lever`` in ``[lo, hi]`` reaching ``target`` at ``deadline``.

    Args:
        ctx: Projection context.
        base: Other lever settings, held fixed.
        lever: Name of the lever to move (one of :data:`SOLVABLE`).
        target: Required 18-week share (0.92 for the standard).
        deadline: Month end by which it must be reached.
        lo: Bottom of the search range (model units, e.g. 0.01 = 1% a year).
        hi: Top of the search range.
        grid: Candidates per batch.

    Returns:
        A :class:`SolverResult`.

    Raises:
        ValueError: If ``lever`` cannot be solved for.
    """
    if lever not in SOLVABLE:
        raise ValueError(f"Cannot solve for {lever!r}; choose one of {SOLVABLE}")
    values = np.linspace(lo, hi, grid)
    shares, _ = _shares(ctx, base, lever, values, deadline)
    monotonic = bool(np.all(np.diff(shares) >= -1e-6))
    ok = np.nonzero(shares >= target)[0]
    if len(ok) == 0:
        best = values[-1]
        return SolverResult(lever, None, False, float(shares[-1]), float(best), None, monotonic)
    if ok[0] == 0:
        value = values[0]
    else:
        fine = np.linspace(values[ok[0] - 1], values[ok[0]], grid)
        fine_shares, _ = _shares(ctx, base, lever, fine, deadline)
        value = fine[np.nonzero(fine_shares >= target)[0][0]]
    final = project(ctx, [base.with_(**{lever: float(value)})])
    return SolverResult(
        lever=lever,
        value=float(value),
        reachable=True,
        share_at_deadline=float(share_at(final, deadline)[0]),
        best_value=float(value),
        first_hit=first_month_reaching(final, target),
        monotonic=monotonic,
    )
