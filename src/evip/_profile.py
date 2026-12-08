"""Profile-likelihood confidence intervals.

Two ways to turn a profile log-likelihood ``lp(z)`` into an interval
``{z : lp(z) >= lmax - chi2_1(conf) / 2}``:

* ``grid_interval``: evir's method. Evaluate ``lp`` on a fixed grid, drop
  points far below the maximum, interpolate with R's fmm spline at 200 points
  and take the extreme grid points above the cut-off. The result depends on
  the grid range (for ``gpd.q``, the plot's x-range) and is limited by its
  resolution.
* ``root_interval``: the endpoints solved exactly (Brent's method), after
  bracketing outward from the estimate.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import optimize, stats

from ._optim import nmmin
from ._rcompat import spline


@dataclass
class CIResult:
    """A point estimate with a confidence interval.

    ``profile`` holds the profile log-likelihood points that were evaluated
    (for plotting); ``max_loglik`` is the log-likelihood at the estimate.
    """

    estimate: float
    lower: float
    upper: float
    conf: float
    method: str
    se: float = math.nan
    max_loglik: float = math.nan
    profile: pd.DataFrame | None = field(default=None, repr=False)

    def as_series(self) -> pd.Series:
        d = {"lower": self.lower, "estimate": self.estimate, "upper": self.upper}
        if self.method == "wald":
            d = {"lower": self.lower, "estimate": self.estimate, "se": self.se,
                 "upper": self.upper}
        return pd.Series(d)

    def __iter__(self):  # allows ``lower, est, upper = result``
        return iter((self.lower, self.estimate, self.upper))


def chi2_cut(conf: float) -> float:
    return stats.chi2.ppf(conf, 1) / 2


def grid_interval(xs, lps, lmax: float, conf: float, keep_conf: float):
    """evir's spline-on-a-grid interval. Returns ``(lower, upper, smooth_x, smooth_y)``."""
    xs, lps = np.asarray(xs, float), np.asarray(lps, float)
    crit = lmax - stats.chi2.ppf(keep_conf, 1) / 2
    cond = lps > crit
    xs, lps = xs[cond], lps[cond]
    ok = ~np.isnan(xs) & ~np.isnan(lps)
    sx, sy = spline(xs[ok], lps[ok], n=200)
    inside = sx[sy > lmax - stats.chi2.ppf(conf, 1) / 2]
    if inside.size == 0:  # R: min()/max() of nothing give Inf/-Inf (with a warning)
        return math.inf, -math.inf, sx, sy
    return float(inside.min()), float(inside.max()), sx, sy


class Profile:
    """Profile log-likelihood ``lp(z) = -min_theta nll(theta; z)`` with warm starts.

    ``nll_given(z)`` returns a function of the nuisance parameters ``theta``.
    Each evaluation starts from the solution at the nearest ``z`` already
    evaluated (falling back to ``fallback_starts``), and the optimum is found
    with R's Nelder–Mead to a tight tolerance, with restarts.
    """

    def __init__(self, nll_given: Callable, start, fallback_starts=()):
        self.nll_given = nll_given
        self.start = np.atleast_1d(np.asarray(start, float))
        self.fallback = [np.atleast_1d(np.asarray(s, float)) for s in fallback_starts]
        self.points: dict[float, tuple[float, np.ndarray]] = {}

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
        res = nmmin(fn, start, reltol=1e-12, maxit=5000)
        for _ in range(3):  # restarts from the solution escape Nelder-Mead stalls
            again = nmmin(fn, res.par, reltol=1e-12, maxit=5000)
            improved = again.value < res.value - 1e-12 * (abs(res.value) + 1e-12)
            if again.value < res.value:
                res = again
            if not improved:
                break
        val, par = -res.value, res.par
        self.points[z] = (val, par)
        return val

    def frame(self) -> pd.DataFrame:
        zs = sorted(self.points)
        return pd.DataFrame({"x": zs, "loglik": [self.points[z][0] for z in zs]})


def root_interval(lp: Callable[[float], float], est: float, lmax: float, conf: float,
                  scale: float, lower_limit: float = -math.inf,
                  upper_limit: float = math.inf, max_doublings: int = 60):
    """Solve ``lp(z) = lmax - chi2_1(conf)/2`` on each side of ``est``.

    Brackets by stepping ``scale * 2^j`` away from ``est``. If ``lp`` is still
    above the cut-off at a hard limit (or after ``max_doublings``), that side is
    returned as the limit (``±inf`` if unbounded).
    """
    target = lmax - chi2_cut(conf)

    def g(z):
        v = lp(z)
        return (v if math.isfinite(v) else -1e300) - target

    def side(direction, limit):
        prev = est
        for j in range(max_doublings):
            z = est + direction * scale * 2.0 ** j
            if (direction < 0 and z <= limit) or (direction > 0 and z >= limit):
                z = limit + (est - limit) * 1e-9 if math.isfinite(limit) else z
                if g(z) >= 0:
                    return float(limit)
                return optimize.brentq(g, *sorted((prev, z)), xtol=1e-12 * max(1, abs(est)),
                                       rtol=1e-12)
            if g(z) < 0:
                return optimize.brentq(g, *sorted((prev, z)), xtol=1e-12 * max(1, abs(est)),
                                       rtol=1e-12)
            prev = z
        return direction * math.inf

    return side(-1, lower_limit), side(+1, upper_limit)


def bracket_scale(se: float, fallback: float) -> float:
    """Step size for bracketing the interval endpoints: the delta-method
    standard error if it is usable, else ``fallback``."""
    return se if math.isfinite(se) and se > 0 else fallback


def profile_ci(prof: Profile, est: float, lmax: float, conf: float, scale: float, *,
               lower_limit: float = -math.inf, display_points=()) -> CIResult:
    """Profile-likelihood interval with exactly solved endpoints, as a ``CIResult``.

    ``display_points`` are further values of the parameter at which the profile
    is evaluated (after the endpoints are found), so that ``CIResult.profile``
    covers the range that evir's plots show; they do not affect the interval.
    """
    lower, upper = root_interval(prof, est, lmax, conf, scale, lower_limit=lower_limit)
    for z in display_points:
        prof(float(z))
    return CIResult(est, lower, upper, conf, "likelihood", max_loglik=lmax, profile=prof.frame())
