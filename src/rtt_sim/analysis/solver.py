"""Find the smallest lever setting that reaches the 18-week target on time.

The 18-week share at the deadline rises smoothly with each solvable lever
(property-tested for capacity), so the search brackets the target between the
two ends of the range and closes in with the Illinois method, a safeguarded
form of false position. That takes about six to ten projections, which matters
on a small server: a full grid search needed over sixty. The answer returned
is the low end of the final bracket that still reaches the target, so it is
never just short. Pure functions, no I/O.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from rtt_sim.analysis.scenario import (
    Context,
    Levers,
    Projection,
    first_month_reaching,
    project,
    share_at,
)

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
    monotonic: bool  # every evaluated point was consistent with a rising share


def _share(
    ctx: Context, base: Levers, lever: str, value: float, deadline: pd.Timestamp
) -> tuple[float, Projection]:
    pr = project(ctx, [base.with_(**{lever: float(value)})])
    return float(share_at(pr, deadline)[0]), pr


def solve(
    ctx: Context,
    base: Levers,
    lever: str,
    target: float,
    deadline: pd.Timestamp,
    lo: float,
    hi: float,
    tol: float = 5e-4,
    max_iter: int = 30,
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
        tol: Width of the final bracket, in lever units (5e-4 = 0.05 points of growth;
            par is shown to one decimal place).
        max_iter: Safety limit on refinement steps.

    Returns:
        A :class:`SolverResult`.

    Raises:
        ValueError: If ``lever`` cannot be solved for.
    """
    if lever not in SOLVABLE:
        raise ValueError(f"Cannot solve for {lever!r}; choose one of {SOLVABLE}")
    # Nothing after the deadline matters, so stop the simulation there.
    ctx = replace(ctx, horizon_end=min(ctx.horizon_end, deadline + pd.offsets.MonthEnd(0)))
    ends = project(ctx, [base.with_(**{lever: lo}), base.with_(**{lever: hi})])
    f_lo, f_hi = (share_at(ends, deadline) - target).tolist()
    seen = [(lo, f_lo), (hi, f_hi)]
    if f_hi < 0:
        return SolverResult(lever, None, False, f_hi + target, hi, None, f_hi >= f_lo)
    best: tuple[Projection, int] = (ends, 1)  # projection (and batch row) at the answer
    if f_lo >= 0:
        value, best = lo, (ends, 0)
    else:
        a, fa, b, fb = lo, f_lo, hi, f_hi
        side = 0
        for _ in range(max_iter):
            if b - a <= tol:
                break
            c = b - fb * (b - a) / (fb - fa)
            c = min(max(c, a + 0.1 * tol), b - 0.1 * tol)
            share_c, pr_c = _share(ctx, base, lever, c, deadline)
            fc = share_c - target
            seen.append((c, fc))
            if fc >= 0:
                b, fb, best = c, fc, (pr_c, 0)
                if side == 1:
                    fa /= 2  # Illinois step: stop the stale end from stalling the search
                side = 1
            else:
                a, fa = c, fc
                if side == -1:
                    fb /= 2
                side = -1
        value = b
    pts = sorted(seen)
    monotonic = bool(np.all(np.diff([f for _, f in pts]) >= -1e-6))
    final, row = best
    return SolverResult(
        lever=lever,
        value=float(value),
        reachable=True,
        share_at_deadline=float(share_at(final, deadline)[row]),
        best_value=float(value),
        first_hit=first_month_reaching(final, target, row),
        monotonic=monotonic,
    )
