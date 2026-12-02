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


def solve_intensities(
    stock: Array,
    exposure: Array,
    curves: Array,
    mu: Array,
    targets: Array,
    iterations: int = 40,
    tol: float = 1e-9,
    initial: Array | None = None,
) -> Array:
    """Solve for intensity multipliers so each targeted exit stream hits its target.

    For streams ``j = 1..J`` with curves ``s_j`` and a fixed background intensity
    ``mu``, find ``theta_j >= 0`` such that
    ``E_j = sum_m x_m (1 - e^{-Lambda_m}) theta_j s_j[m] / S_m = c_j``, where
    ``S_m = sum_j theta_j s_j[m] + mu[m]`` and ``Lambda_m = S_m * exposure_m``.
    Uses a damped Newton iteration with the analytic Jacobian.

    Args:
        stock: ``(B, M)`` people exposed this week (new arrivals plus each band).
        exposure: ``(M,)`` fraction of the week each group is exposed.
        curves: ``(J, M)`` relative intensity curve for each targeted stream.
        mu: ``(M,)`` fixed (untargeted) intensity per group.
        targets: ``(B, J)`` feasible weekly totals for each stream.
        iterations: Maximum Newton steps.
        tol: Relative tolerance on each stream's total.
        initial: Optional starting multipliers (last week's answer converges faster).

    Returns:
        ``(B, J)`` non-negative multipliers.
    """
    weighted = np.einsum("bm,jm,m->bj", stock, curves, exposure)
    theta = np.where(weighted > 0, targets / np.maximum(weighted, _EPS), 0.0)
    if initial is not None:
        theta = np.where((initial > 0) & (targets > 0), initial, theta)
    if curves.shape[0] == 2:
        return _solve_two(stock, exposure, curves, mu, targets, theta, iterations, tol)
    eye = np.eye(curves.shape[0])
    for _ in range(iterations):
        a = theta[:, :, None] * curves[None, :, :]  # (B, J, M)
        s = a.sum(axis=1) + mu + _EPS  # (B, M)
        e = np.exp(-s * exposure)
        p = 1.0 - e
        totals = np.einsum("bm,bjm->bj", stock * p / s, a)
        resid = totals - targets
        if np.all(np.abs(resid) <= tol * np.maximum(targets, 1.0)):
            break
        # dE_j/dtheta_l = sum_m x [e expo s_l a_j / S + p (delta_jl s_j / S - a_j s_l / S^2)]
        term1 = np.einsum("bm,lm,bjm->bjl", stock * e * exposure / s, curves, a)
        term2 = np.einsum("bm,jm,jl->bjl", stock * p / s, curves, eye)
        term3 = np.einsum("bm,bjm,lm->bjl", stock * p / s**2, a, curves)
        jac = term1 + term2 - term3 + 1e-12 * eye
        step = np.linalg.solve(jac, resid[..., None])[..., 0]
        # Damping: never step more than halfway to zero, so theta stays positive.
        theta = np.where(step > 0.5 * theta, 0.5 * theta, theta - step)
        theta = np.where(targets > 0, theta, 0.0)
    return theta


def _solve_two(
    stock: Array,
    exposure: Array,
    curves: Array,
    mu: Array,
    targets: Array,
    theta: Array,
    iterations: int,
    tol: float,
) -> Array:
    """The same Newton iteration written out for two streams (every projection).

    Plain elementwise arithmetic and a closed-form 2x2 solve, which is several
    times cheaper than the general einsum path on a small server.
    """
    s_a, s_n = curves
    th_a, th_n = theta[:, 0].copy(), theta[:, 1].copy()
    cap_a, cap_n = targets[:, 0], targets[:, 1]
    for _ in range(iterations):
        a = th_a[:, None] * s_a
        b = th_n[:, None] * s_n
        s = a + b + mu + _EPS
        e = np.exp(-s * exposure)
        q = stock * (1.0 - e) / s
        ra = (q * a).sum(axis=1) - cap_a
        rn = (q * b).sum(axis=1) - cap_n
        if np.all(np.abs(ra) <= tol * np.maximum(cap_a, 1.0)) and np.all(
            np.abs(rn) <= tol * np.maximum(cap_n, 1.0)
        ):
            break
        g = stock * e * exposure / s
        h = q / s
        d_aa = (g * s_a * a + q * s_a - h * a * s_a).sum(axis=1)
        d_an = (g * s_n * a - h * a * s_n).sum(axis=1)
        d_na = (g * s_a * b - h * b * s_a).sum(axis=1)
        d_nn = (g * s_n * b + q * s_n - h * b * s_n).sum(axis=1)
        det = d_aa * d_nn - d_an * d_na
        safe = np.abs(det) > _EPS
        step_a = np.where(safe, (d_nn * ra - d_an * rn) / np.where(safe, det, 1.0), 0.0)
        step_n = np.where(safe, (d_aa * rn - d_na * ra) / np.where(safe, det, 1.0), 0.0)
        # Damping: never step more than halfway to zero, so theta stays positive.
        th_a = np.where(step_a > 0.5 * th_a, 0.5 * th_a, th_a - step_a)
        th_n = np.where(step_n > 0.5 * th_n, 0.5 * th_n, th_n - step_n)
        th_a = np.where(cap_a > 0, th_a, 0.0)
        th_n = np.where(cap_n > 0, th_n, 0.0)
    return np.stack([th_a, th_n], axis=1)


def solve_thetas(
    stock: Array,
    exposure: Array,
    s_a: Array,
    s_n: Array,
    mu: Array,
    cap_a: Array,
    cap_n: Array,
) -> tuple[Array, Array]:
    """Two-stream convenience wrapper around :func:`solve_intensities`.

    Args:
        stock: ``(B, M)`` people exposed this week.
        exposure: ``(M,)`` exposure per group.
        s_a: ``(M,)`` admitted priority curve.
        s_n: ``(M,)`` non-admitted priority curve.
        mu: ``(M,)`` fixed removal intensity.
        cap_a: ``(B,)`` admitted target.
        cap_n: ``(B,)`` non-admitted target.

    Returns:
        ``(theta_A, theta_N)``.
    """
    theta = solve_intensities(
        stock, exposure, np.stack([s_a, s_n]), mu, np.stack([cap_a, cap_n], axis=1)
    )
    return theta[:, 0], theta[:, 1]


def simulate(
    initial: Array,
    starts: Array,
    capacity_admitted: Array,
    capacity_nonadmitted: Array,
    params: EngineParams,
    removal_targets: Array | None = None,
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
        removal_targets: Optional ``(T,)`` or ``(B, T)`` unreported removals per week.
            When given, removals are driven to these totals with ``removal_rate``
            used only as their shape across bands (used to replay history). When
            omitted, ``removal_rate`` acts as a fixed intensity (used in projections).
        max_weekly_exit_share: Cap on the share of exposed people who can leave in
            one week. When capacity exceeds this, it is not binding: the list is
            effectively cleared and the unused capacity is recorded as a shortfall.
        record_bands: Keep exits by band (needed for calibration, costly for big batches).

    Returns:
        A :class:`WeeklyRun`.

    Raises:
        ValueError: On mismatched shapes or negative inputs.
    """
    k = params.n_bands
    arrays = [initial, starts, capacity_admitted, capacity_nonadmitted]
    if removal_targets is not None:
        arrays.append(removal_targets)
    arrays = [_as_batch(x, 2) for x in arrays]
    batch = max(x.shape[0] for x in arrays)
    arrays = [np.broadcast_to(x, (batch, x.shape[1])).copy() for x in arrays]
    n, r, ca, cn = arrays[:4]
    cu = arrays[4] if removal_targets is not None else None
    weeks = r.shape[1]
    if n.shape[1] != k:
        raise ValueError(f"initial has {n.shape[1]} bands, params have {k}")
    if any(x.shape[1] != weeks for x in arrays[2:]):
        raise ValueError("starts, capacities and removal targets must cover the same weeks")
    if any((x < 0).any() for x in arrays):
        raise ValueError("stocks, starts, capacities and targets must be non-negative")

    exposure = np.concatenate([[params.new_exposure], np.ones(k)])
    s_a = _over_week(params.priority_admitted)
    s_n = _over_week(params.priority_nonadmitted)
    s_u = _over_week(params.removal_rate)
    if cu is None:
        curves, mu = np.stack([s_a, s_n]), s_u
    else:
        curves, mu = np.stack([s_a, s_n, s_u]), np.zeros_like(s_u)
    eligible = np.where(curves.sum(axis=0) + mu > 0, 1.0, 0.0)

    stocks = np.empty((batch, weeks + 1, k))
    stocks[:, 0] = n
    out = np.empty((3, batch, weeks))
    shortfall = np.zeros((batch, weeks))
    by_band = np.empty((3, batch, weeks, k + 1)) if record_bands else None
    theta_prev: Array | None = None

    for t in range(weeks):
        x = np.concatenate([r[:, t : t + 1], n], axis=1)
        wanted = np.stack([ca[:, t], cn[:, t]] + ([cu[:, t]] if cu is not None else []), axis=1)
        limit = max_weekly_exit_share * (x * eligible * exposure).sum(axis=1)
        demand = wanted.sum(axis=1)
        scale = np.where(demand > limit, limit / np.maximum(demand, _EPS), 1.0)
        targets = wanted * scale[:, None]
        shortfall[:, t] = demand - targets.sum(axis=1)

        theta = solve_intensities(x, exposure, curves, mu, targets, initial=theta_prev)
        theta_prev = theta
        a = theta[:, :, None] * curves[None, :, :]
        if cu is None:
            a = np.concatenate([a, np.broadcast_to(mu, (batch, 1, k + 1))], axis=1)
        s = a.sum(axis=1) + _EPS
        p = 1.0 - np.exp(-s * exposure)
        exits = x[:, None, :] * (p / s)[:, None, :] * a  # (B, 3, K + 1)
        surv = np.maximum(x - exits.sum(axis=1), 0.0)

        n = np.concatenate(
            [surv[:, :1], surv[:, 1 : k - 1], surv[:, k - 1 : k] + surv[:, k:]], axis=1
        )
        stocks[:, t + 1] = n
        out[:, :, t] = exits.sum(axis=2).T
        if by_band is not None:
            by_band[:, :, t] = exits.transpose(1, 0, 2)

    return WeeklyRun(stocks, r, out[0], out[1], out[2], shortfall, by_band)
