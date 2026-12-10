"""Profile-likelihood confidence intervals ``{z : lp(z) >= lmax - chi2_1(conf)/2}``:
evir's grid and spline (``grid_interval``, legacy) or exactly solved endpoints
(``profile_ci``)."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import optimize, stats

from ._optim import nmmin_restarted
from ._rcompat import spline
from ._validate import warn


@dataclass
class CIResult:
    """A point estimate with a confidence interval. ``profile`` holds the
    evaluated profile log-likelihood points (for plotting); ``max_loglik`` is
    the log-likelihood at the estimate."""

    estimate: float
    lower: float
    upper: float
    conf: float
    method: str
    se: float = math.nan
    max_loglik: float = math.nan
    profile: pd.DataFrame | None = field(default=None, repr=False)

    def as_series(self) -> pd.Series:
        d = {"lower": self.lower, "estimate": self.estimate}
        if self.method == "wald":
            d["se"] = self.se
        return pd.Series({**d, "upper": self.upper})

    def __iter__(self):  # allows ``lower, est, upper = result``
        return iter((self.lower, self.estimate, self.upper))


def chi2_cut(conf: float) -> float:
    return stats.chi2.ppf(conf, 1) / 2


def grid_interval(xs, lps, lmax: float, conf: float, keep_conf: float) -> tuple[float, float]:
    """evir's interval: the grid points with ``lp`` above the ``keep_conf`` cut-off,
    interpolated by R's spline at 200 points; the extreme points above the
    ``conf`` cut-off. Limited by the grid's range and resolution (B6, B7)."""
    xs, lps = np.asarray(xs, float), np.asarray(lps, float)
    keep = lps > lmax - chi2_cut(keep_conf)
    if not keep.any():  # R: spline() fails with "zero non-NA points"
        raise ValueError("no profile-likelihood grid point is near the maximum, so evir's "
                         "interval is undefined; use legacy=False")
    sx, sy = spline(xs[keep], lps[keep], n=200)
    inside = sx[sy > lmax - chi2_cut(conf)]
    if inside.size == 0:  # R: min()/max() of nothing give Inf/-Inf (with a warning)
        return math.inf, -math.inf
    return float(inside.min()), float(inside.max())


class Profile:
    """Profile log-likelihood ``lp(z) = -min_theta nll_given(z)(theta)``.

    Each evaluation starts from the first feasible of: the solution at the
    nearest ``z`` already evaluated, ``start``, ``fallback_starts``; then runs
    R's Nelder–Mead to a tight tolerance, with restarts, in units of ``scale``
    (see :func:`~evip._optim.nmmin_restarted`).
    """

    def __init__(self, nll_given: Callable, start, fallback_starts=(), scale=None):
        self.nll_given = nll_given
        self.start = np.atleast_1d(np.asarray(start, float))
        self.fallback = [np.atleast_1d(np.asarray(s, float)) for s in fallback_starts]
        self.scale = scale
        self.points: dict[float, tuple[float, np.ndarray]] = {}
        self.unconverged = 0  # evaluations where the optimiser hit its limit

    @np.errstate(all="ignore")
    def __call__(self, z: float) -> float:
        z = float(z)
        if z in self.points:
            return self.points[z][0]
        fn = self.nll_given(z)
        starts = []
        if self.points:
            near = min(self.points, key=lambda k: abs(k - z))
            starts.append(self.points[near][1])
        starts += [self.start, *self.fallback]
        start = next((s for s in starts if math.isfinite(fn(s))), None)
        if start is None:  # no feasible starting point: z is outside the model's range
            self.points[z] = (-math.inf, starts[0])
            return -math.inf
        res = nmmin_restarted(fn, start, 3, self.scale, reltol=1e-12, maxit=5000, big=math.inf)
        self.unconverged += res.convergence != 0
        self.points[z] = (-res.value, res.par)
        return -res.value

    def frame(self) -> pd.DataFrame:
        zs = sorted(self.points)
        return pd.DataFrame({"x": zs, "loglik": [self.points[z][0] for z in zs]})


def profile_ci(prof: Profile, est: float, lmax: float, conf: float, se: float, *,
               fallback_step: float, lower_limit: float = -math.inf,
               display_points=()) -> CIResult:
    """Profile-likelihood interval with the endpoints solved exactly (Brent).

    The profile is evaluated at ``est`` first (so the fit's parameters start
    it), then each endpoint is bracketed by steps of ``se * 2^j`` away from
    ``est`` (``fallback_step`` if ``se``, a delta-method standard error, is
    unusable). A side still above the cut-off at ``lower_limit`` ends there;
    one that never crosses it is infinite. ``display_points`` are evaluated
    afterwards so that ``CIResult.profile`` spans what evir plots; they do not
    move the interval.
    """
    step = se if math.isfinite(se) and se > 0 else fallback_step
    target = lmax - chi2_cut(conf)

    def g(z):
        v = prof(z)
        return (v if math.isfinite(v) else -1e300) - target

    if not g(est) > 0:
        raise ValueError("the profile likelihood at the estimate is below the cut-off, so the "
                         "fit is not at its maximum (not converged or degenerate)")

    def endpoint(direction, limit):
        prev = est
        for j in range(60):
            z = est + direction * step * 2.0 ** j
            at_limit = z <= limit if direction < 0 else z >= limit
            if at_limit:
                z = limit + (est - limit) * 1e-9
                if g(z) >= 0:
                    return float(limit)
            elif g(z) >= 0:
                prev = z
                continue
            return optimize.brentq(g, min(prev, z), max(prev, z), xtol=1e-12 * step, rtol=1e-12)
        return direction * math.inf

    lower, upper = endpoint(-1, lower_limit), endpoint(1, math.inf)
    if prof.unconverged:
        warn(f"the optimiser did not converge at {prof.unconverged} profile point(s); "
             "the interval may be inaccurate", RuntimeWarning)
    for z in display_points:
        prof(float(z))
    return CIResult(est, lower, upper, conf, "likelihood", max_loglik=lmax, profile=prof.frame())
