"""Weekly cohort engine for the RTT waiting list.

The state is the number of open pathways by completed weeks waited,
``n[a]`` for ``a = 0 .. n_bands - 1``; the last band is open-ended (104+ weeks
from April 2021, 52+ before). Each weekly tick:

1. New clock starts arrive and are exposed to exits for half a week.
2. Three competing exits act on every band: admitted clock stops (A),
   non-admitted clock stops (N) and unreported removals (U), with intensities
   ``theta_A * s_A[a]``, ``theta_N * s_N[a]`` and ``mu[a]``.
3. ``theta_A`` and ``theta_N`` are solved so that clock stops equal the week's
   capacity: exits are capacity-led, and the priority curves ``s`` decide who
   gets treated.
4. Survivors age by one week; the top band absorbs its own survivors.

Exits use the discrete-time competing-risks form
``x_k = n * (1 - exp(-lambda)) * lambda_k / lambda``, so no band can go negative,
and the list changes by exactly ``starts - exits`` every week.

All arrays carry a leading batch dimension so many scenarios (Monte Carlo draws,
solver candidates) run in one vectorised pass. This module does no I/O.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
_EPS = 1e-12


@dataclass(frozen=True)
class EngineParams:
    """Calibrated parameters that stay fixed through a run.

    Attributes:
        priority_admitted: Relative chance of an admitted clock stop at each wait band.
        priority_nonadmitted: Relative chance of a non-admitted clock stop at each band.
        removal_rate: Weekly unreported-removal intensity at each band.
        new_exposure: Fraction of a week new arrivals are exposed to exits.
    """

    priority_admitted: Array
    priority_nonadmitted: Array
    removal_rate: Array
    new_exposure: float = 0.5

    def __post_init__(self) -> None:
        shapes = {
            a.shape for a in (self.priority_admitted, self.priority_nonadmitted, self.removal_rate)
        }
        if len(shapes) != 1 or len(next(iter(shapes))) != 1:
            raise ValueError("Priority curves and removal rate must be 1-D and the same length")
        for name in ("priority_admitted", "priority_nonadmitted", "removal_rate"):
            if np.any(getattr(self, name) < 0) or not np.all(np.isfinite(getattr(self, name))):
                raise ValueError(f"{name} must be finite and non-negative")
        if not 0 <= self.new_exposure <= 1:
            raise ValueError("new_exposure must be between 0 and 1")

    @property
    def n_bands(self) -> int:
        """Number of wait bands, including the open top band."""
        return int(self.removal_rate.shape[0])


@dataclass(frozen=True)
class WeeklyRun:
    """Result of a weekly simulation.

    Shapes use ``B`` for batch, ``T`` for weeks and ``K`` for bands.

    Attributes:
        stocks: ``(B, T + 1, K)`` waiting list by band at the end of each week;
            index 0 is the starting state.
        starts: ``(B, T)`` clock starts each week.
        admitted: ``(B, T)`` admitted clock stops each week.
        nonadmitted: ``(B, T)`` non-admitted clock stops each week.
        removals: ``(B, T)`` unreported removals each week.
        capacity_shortfall: ``(B, T)`` clock stops the capacity allowed for but the
            list could not supply (zero while capacity is binding).
        exits_by_band: Optional ``(3, B, T, K + 1)`` exits by cause (A, N, U) and band;
            band 0 is that week's new arrivals, band ``a + 1`` is wait band ``a``.
    """

    stocks: Array
    starts: Array
    admitted: Array
    nonadmitted: Array
    removals: Array
    capacity_shortfall: Array
    exits_by_band: Array | None = None

    @property
    def waiting_list(self) -> Array:
        """``(B, T + 1)`` total waiting list at the end of each week."""
        return self.stocks.sum(axis=2)


def _over_week(curve: Array) -> Array:
    """Intensity felt during a week by each exposed group.

    Curves are defined by the wait band *at the moment of exit*, which is how
    NHS England reports completed pathways. A cohort that starts the week in
    band ``a`` spends it moving from band ``a`` into band ``a + 1``, so it feels
    the average of the two. New arrivals spend their first week in band 0; the
    open top band stays put. Returns ``(K + 1,)``: new arrivals, then bands.
    """
    nxt = np.concatenate([curve[1:], curve[-1:]])
    return np.concatenate([curve[:1], 0.5 * (curve + nxt)])


def stop_band_exits(exits_by_start_band: Array) -> Array:
    """Re-express exits by the band people were in when they stopped.

    The engine records exits by the band each cohort started the week in (index
    0 is new arrivals). Half of a cohort's exits happen after it has crossed into
    the next band, which matches the reporting basis of completed pathways.

    Args:
        exits_by_start_band: ``(..., K + 1)`` exits, new arrivals first.

    Returns:
        ``(..., K)`` exits by band at the time of the clock stop.
    """
    bands = exits_by_start_band[..., 1:]
    out = 0.5 * bands.copy()
    out[..., 1:] += 0.5 * bands[..., :-1]
    out[..., -1] += 0.5 * bands[..., -1]
    out[..., 0] += exits_by_start_band[..., 0]
    return out


def _as_batch(x: Array, ndim: int) -> Array:
    x = np.asarray(x, dtype=np.float64)
    return x[None, ...] if x.ndim == ndim - 1 else x


def solve_thetas(
    stock: Array,
    exposure: Array,
    s_a: Array,
    s_n: Array,
    mu: Array,
    cap_a: Array,
    cap_n: Array,
    iterations: int = 30,
    tol: float = 1e-9,
) -> tuple[Array, Array]:
    """Solve for the capacity multipliers so expected clock stops equal capacity.

    Uses a damped two-dimensional Newton iteration on
    ``E_k(theta_A, theta_N) = sum_a n_a (1 - e^{-Lambda_a}) theta_k s_k[a] / S_a = c_k``
    with ``S_a = theta_A s_A[a] + theta_N s_N[a] + mu[a]`` and ``Lambda_a = S_a * exposure_a``.

    Args:
        stock: ``(B, M)`` people exposed this week (new arrivals plus each band).
        exposure: ``(M,)`` fraction of the week each group is exposed.
        s_a: ``(M,)`` admitted priority curve per group.
        s_n: ``(M,)`` non-admitted priority curve per group.
        mu: ``(M,)`` unreported-removal intensity per group.
        cap_a: ``(B,)`` feasible admitted capacity target.
        cap_n: ``(B,)`` feasible non-admitted capacity target.
        iterations: Maximum Newton steps.
        tol: Relative tolerance on clock stops.

    Returns:
        ``(theta_A, theta_N)``, each ``(B,)`` and non-negative.
    """
    wa = (stock * s_a * exposure).sum(axis=1)
    wn = (stock * s_n * exposure).sum(axis=1)
    th_a = np.where(wa > 0, cap_a / np.maximum(wa, _EPS), 0.0)
    th_n = np.where(wn > 0, cap_n / np.maximum(wn, _EPS), 0.0)
    for _ in range(iterations):
        a = th_a[:, None] * s_a
        b = th_n[:, None] * s_n
        s = a + b + mu + _EPS
        lam = s * exposure
        e = np.exp(-lam)
        p = 1.0 - e
        ea = (stock * p * a / s).sum(axis=1)
        en = (stock * p * b / s).sum(axis=1)
        ra, rn = ea - cap_a, en - cap_n
        if np.all(np.abs(ra) <= tol * np.maximum(cap_a, 1.0)) and np.all(
            np.abs(rn) <= tol * np.maximum(cap_n, 1.0)
        ):
            break
        # Jacobian of (E_A, E_N) with respect to (theta_A, theta_N).
        d_aa = (stock * (e * s_a * exposure * a / s + p * s_a * (s - a) / s**2)).sum(axis=1)
        d_an = (stock * (e * s_n * exposure * a / s - p * a * s_n / s**2)).sum(axis=1)
        d_na = (stock * (e * s_a * exposure * b / s - p * b * s_a / s**2)).sum(axis=1)
        d_nn = (stock * (e * s_n * exposure * b / s + p * s_n * (s - b) / s**2)).sum(axis=1)
        det = d_aa * d_nn - d_an * d_na
        safe = np.abs(det) > _EPS
        step_a = np.where(safe, (d_nn * ra - d_an * rn) / np.where(safe, det, 1.0), 0.0)
        step_n = np.where(safe, (d_aa * rn - d_na * ra) / np.where(safe, det, 1.0), 0.0)
        # Damping: never step more than halfway to zero, so theta stays positive.
        th_a = np.where(step_a > 0.5 * th_a, 0.5 * th_a, th_a - step_a)
        th_n = np.where(step_n > 0.5 * th_n, 0.5 * th_n, th_n - step_n)
        th_a = np.where(cap_a > 0, th_a, 0.0)
        th_n = np.where(cap_n > 0, th_n, 0.0)
    return th_a, th_n


def simulate(
    initial: Array,
    starts: Array,
    capacity_admitted: Array,
    capacity_nonadmitted: Array,
    params: EngineParams,
    max_weekly_exit_share: float = 0.9,
    record_bands: bool = False,
) -> WeeklyRun:
    """Run the weekly engine.

    Args:
        initial: ``(K,)`` or ``(B, K)`` waiting list by band at the start.
        starts: ``(T,)`` or ``(B, T)`` clock starts per week.
        capacity_admitted: ``(T,)`` or ``(B, T)`` admitted clock-stop capacity per week.
        capacity_nonadmitted: ``(T,)`` or ``(B, T)`` non-admitted capacity per week.
        params: Priority curves and removal rates.
        max_weekly_exit_share: Cap on the share of exposed people who can stop in
            one week. When capacity exceeds this, it is not binding: the list is
            effectively cleared and the unused capacity is recorded as a shortfall.
        record_bands: Keep exits by band (needed for calibration, costly for big batches).

    Returns:
        A :class:`WeeklyRun`.

    Raises:
        ValueError: On mismatched shapes or negative inputs.
    """
    k = params.n_bands
    n = _as_batch(initial, 2).copy()
    r = _as_batch(starts, 2)
    ca = _as_batch(capacity_admitted, 2)
    cn = _as_batch(capacity_nonadmitted, 2)
    batch = max(x.shape[0] for x in (n, r, ca, cn))
    n, r, ca, cn = (np.broadcast_to(x, (batch, x.shape[1])).copy() for x in (n, r, ca, cn))
    weeks = r.shape[1]
    if n.shape[1] != k:
        raise ValueError(f"initial has {n.shape[1]} bands, params have {k}")
    if ca.shape[1] != weeks or cn.shape[1] != weeks:
        raise ValueError("starts and capacities must cover the same number of weeks")
    if (n < 0).any() or (r < 0).any() or (ca < 0).any() or (cn < 0).any():
        raise ValueError("stocks, starts and capacities must be non-negative")

    exposure = np.concatenate([[params.new_exposure], np.ones(k)])
    s_a = _over_week(params.priority_admitted)
    s_n = _over_week(params.priority_nonadmitted)
    mu = _over_week(params.removal_rate)

    stocks = np.empty((batch, weeks + 1, k))
    stocks[:, 0] = n
    out_a = np.empty((batch, weeks))
    out_n = np.empty((batch, weeks))
    out_u = np.empty((batch, weeks))
    shortfall = np.zeros((batch, weeks))
    by_band = np.empty((3, batch, weeks, k + 1)) if record_bands else None

    for t in range(weeks):
        x = np.concatenate([r[:, t : t + 1], n], axis=1)
        exposed = (x * np.where(s_a + s_n > 0, 1.0, 0.0) * exposure).sum(axis=1)
        limit = max_weekly_exit_share * exposed
        demand = ca[:, t] + cn[:, t]
        scale = np.where(demand > limit, limit / np.maximum(demand, _EPS), 1.0)
        target_a, target_n = ca[:, t] * scale, cn[:, t] * scale
        shortfall[:, t] = demand - target_a - target_n

        th_a, th_n = solve_thetas(x, exposure, s_a, s_n, mu, target_a, target_n)
        a = th_a[:, None] * s_a
        b = th_n[:, None] * s_n
        s = a + b + mu + _EPS
        p = 1.0 - np.exp(-s * exposure)
        exit_a = x * p * a / s
        exit_n = x * p * b / s
        exit_u = x * p * mu / s
        surv = np.maximum(x - exit_a - exit_n - exit_u, 0.0)

        n = np.concatenate(
            [surv[:, :1], surv[:, 1 : k - 1], surv[:, k - 1 : k] + surv[:, k:]], axis=1
        )
        stocks[:, t + 1] = n
        out_a[:, t] = exit_a.sum(axis=1)
        out_n[:, t] = exit_n.sum(axis=1)
        out_u[:, t] = exit_u.sum(axis=1)
        if by_band is not None:
            by_band[0, :, t], by_band[1, :, t], by_band[2, :, t] = exit_a, exit_n, exit_u

    return WeeklyRun(stocks, r, out_a, out_n, out_u, shortfall, by_band)
