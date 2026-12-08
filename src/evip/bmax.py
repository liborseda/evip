"""Block maxima: GEV and Gumbel fits and return levels (evir ``bmax.R``)."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ._optim import ConvergenceMixin, minimize_nll, nmmin, ses_from
from ._profile import CIResult, Profile, grid_interval, profile_ci
from ._rcompat import r_mean, r_var
from ._validate import (MIN_MAXIMA_GEV, MIN_MAXIMA_GUMBEL, RELIABLE_MAXIMA, check_conf,
                        check_count, finite_values, warn_small)
from .utils import as_series, block_maxima

__all__ = ["GEVFit", "gev", "gumbel", "rlevel_gev"]

_EULER = 0.57722  # the constant evir uses for the moment starting values


@dataclass
class GEVFit(ConvergenceMixin):
    """Result of :func:`gev` or :func:`gumbel` (evir class ``"gev"``).

    ``par_ests``/``par_ses`` are indexed ``["xi", "sigma", "mu"]`` for a GEV
    fit and ``["sigma", "mu"]`` for a Gumbel fit.
    """

    n_all: int | None
    n: int
    data: np.ndarray
    block: int | str | None
    par_ests: pd.Series
    par_ses: pd.Series
    varcov: np.ndarray
    convergence: int  # R's optim code (0 = success)
    nllh_final: float
    legacy: bool = False
    dist: str = "gev"

    def summary(self) -> str:
        lines = [f"{self.dist.upper()} fit to {self.n} "
                 + ("block maxima" if self.block is not None else "observations")
                 + (f" (block = {self.block!r}, {self.n_all} raw observations)"
                    if self.block is not None else ""),
                 f"{'':8s}{'estimate':>14s}{'std.err':>14s}"]
        for k in self.par_ests.index:
            lines.append(f"{k:8s}{self.par_ests[k]:14.6g}{self.par_ses[k]:14.6g}")
        lines.append(f"neg. log-likelihood {self.nllh_final:.6f}; "
                     f"convergence code {self.convergence}")
        return "\n".join(lines)

    def plot(self, which: str = "residuals", **kwargs):
        """Draw a diagnostic plot ("residuals" or "qq"); needs matplotlib.
        See :func:`evip.plot.plot_gev`."""
        from .plot import plot_gev
        return plot_gev(self, which, **kwargs)

    __str__ = summary


def _maxima(data, block, dist, legacy, warn_partial):
    """``(maxima, n_all)``: the block maxima (``data`` if ``block`` is None),
    NaN dropped unless ``legacy`` (R fails on them), checked."""
    s = as_series(data)
    x, n_all = s.to_numpy(), None
    if block is not None:
        n_all = len(s)
        x, lengths = block_maxima(s, block, legacy=legacy)
        if warn_partial and not isinstance(block, str) and lengths[-1] < block:
            warnings.warn(f"final group contains only {lengths[-1]} observations",
                          UserWarning, stacklevel=3)
    if not legacy:
        x = finite_values(x, "block maxima")
    minimum = 2 if legacy else (MIN_MAXIMA_GEV if dist == "gev" else MIN_MAXIMA_GUMBEL)
    detail = "" if n_all is None else f" ({n_all} observations, block={block!r})"
    check_count(x.size, minimum, f"{dist.upper()} fit to block maxima", detail)
    if np.ptp(x) == 0:
        raise ValueError("all block maxima are equal; the distribution cannot be fitted")
    if dist == "gev" and not legacy:
        warn_small(x.size, RELIABLE_MAXIMA, "block maxima", stacklevel=4)
    return x, n_all


def _sigma0(x):
    return math.sqrt(6 * r_var(x)) / math.pi  # Gumbel moment estimate, evir's start


# ------------------------------------------------------------ likelihoods
def _gev_nll(theta, x):
    xi, sigma, mu = theta
    if sigma <= 0:
        return math.inf
    z = (x - mu) / sigma
    if xi == 0:
        return x.size * math.log(sigma) + z.sum() + np.exp(-z).sum()
    xz = xi * z
    if xz.min() <= -1:
        return math.inf
    ly = np.log1p(xz)
    return x.size * math.log(sigma) + (1 + 1 / xi) * ly.sum() + np.exp(-ly / xi).sum()


def _gev_nll_legacy(theta, x):
    # evir's code, with R's scalar maths (libm pow/log, exactly rounded sum)
    xi, sigma, mu = (float(t) for t in theta)
    y = [1 + (xi * (t - mu)) / sigma for t in x]
    if sigma < 0 or min(y) < 0:
        return 1e6
    try:
        term1 = len(y) * math.log(sigma)
        term2 = math.fsum((1 + 1 / xi) * math.log(v) for v in y)
        term3 = math.fsum(math.pow(v, -1 / xi) for v in y)
    except (ValueError, ZeroDivisionError, OverflowError):
        return math.nan
    return term1 + term2 + term3


def _gumbel_nll(theta, x):
    return _gev_nll((0.0, *theta), x)


def _gumbel_nll_legacy(theta, x):
    sigma, mu = (float(t) for t in theta)
    y = [(t - mu) / sigma for t in x]
    if sigma < 0:
        return 1e6
    try:
        return len(y) * math.log(sigma) + math.fsum(y) + math.fsum(math.exp(-v) for v in y)
    except (ValueError, OverflowError):
        return math.nan


# ------------------------------------------------------------------ fits
def _result(x, n_all, block, legacy, dist, names, res, varcov) -> GEVFit:
    return GEVFit(n_all=n_all, n=x.size, data=x, block=block,
                  par_ests=pd.Series(res.par, index=names),
                  par_ses=pd.Series(ses_from(varcov), index=names),
                  varcov=varcov, convergence=res.convergence, nllh_final=res.value,
                  legacy=legacy, dist=dist)


def gev(data, block: int | str | None = None, *, legacy: bool = False,
        control: dict | None = None) -> GEVFit:
    """Fit the GEV by maximum likelihood (evir ``gev``).

    ``data`` are block maxima if ``block`` is None, else the raw series and
    ``block`` a block size or ``"semester"``, ``"quarter"``, ``"month"``,
    ``"year"`` (these need a ``DatetimeIndex``). ``control`` is R's
    ``optim(control = )``.

    By default the optimum is found accurately, a short final block gives a
    warning, calendar blocks stay chronological and NaNs are ignored; at least
    4 maxima are needed, with a :class:`~evip.SmallSampleWarning` below 15.
    ``legacy=True`` reproduces evir (``docs/differences.md``).
    """
    x, n_all = _maxima(data, block, "gev", legacy, warn_partial=not legacy)
    sigma0 = _sigma0(x)
    nll = _gev_nll_legacy if legacy else _gev_nll
    res, varcov = minimize_nll(lambda th: nll(th, x), [0.1, sigma0, r_mean(x) - _EULER * sigma0],
                               legacy=legacy, control=control)
    return _result(x, n_all, block, legacy, "gev", ["xi", "sigma", "mu"], res, varcov)


def gumbel(data, block: int | str | None = None, *, legacy: bool = False,
           control: dict | None = None) -> GEVFit:
    """Fit the Gumbel distribution (GEV with ξ = 0) by maximum likelihood.

    Same arguments as :func:`gev`; unlike evir, calendar blocks are allowed.
    """
    x, n_all = _maxima(data, block, "gumbel", legacy, warn_partial=True)
    sigma0 = _sigma0(x)
    nll = _gumbel_nll_legacy if legacy else _gumbel_nll
    res, varcov = minimize_nll(lambda th: nll(th, x), [sigma0, r_mean(x) - _EULER * sigma0],
                               legacy=legacy, control=control)
    return _result(x, n_all, block, legacy, "gumbel", ["sigma", "mu"], res, varcov)


# ------------------------------------------------------------- return levels
_RL_GRID = (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1, 1.1, 1.2, 1.25, 1.5, 1.75, 2,
            2.25, 2.5, 2.75, 3, 3.25, 3.5, 4.5)


def _rl_pll_legacy(theta, tmp, pp, rli):
    th1, th2 = float(theta[0]), float(theta[1])
    try:
        mu = rli + (th2 * (1 - math.pow(-math.log(1 - pp), -th1))) / th1
        y = [1 + (th1 * (t - mu)) / th2 for t in tmp]
    except (ValueError, ZeroDivisionError, OverflowError):
        return math.nan
    if th2 < 0 or min(y) < 0:
        return 1e6
    try:
        term1 = len(y) * math.log(th2)
        term2 = math.fsum((1 + 1 / th1) * math.log(v) for v in y)
        term3 = math.fsum(math.pow(v, -1 / th1) for v in y)
    except (ValueError, ZeroDivisionError, OverflowError):
        return math.nan
    return term1 + term2 + term3


def _return_level(xi, mu, sigma, pp):
    """The (1 - pp) quantile of the GEV: exceeded on average once in 1/pp blocks."""
    yp = -math.log(1 - pp)
    return mu - sigma * math.log(yp) if xi == 0 else mu + sigma * (yp ** (-xi) - 1) / xi


def rlevel_gev(fit: GEVFit, k_blocks: float = 20, conf: float = 0.95, *,
               legacy: bool = False) -> CIResult:
    """The ``k_blocks`` return level (exceeded on average once in ``k_blocks``
    blocks) of a GEV fit, with a profile-likelihood interval.

    evip solves for the endpoints; evir reads them off a spline through the
    grid ``v * (0.5, …, 4.5)`` around the estimate ``v`` (B7), which
    ``legacy=True`` reproduces.
    """
    if fit.dist != "gev" or "xi" not in fit.par_ests.index:
        raise ValueError("Use this function after a GEV rather than a Gumbel fit")
    k_blocks = float(k_blocks)
    if not (math.isfinite(k_blocks) and k_blocks > 1):
        raise ValueError(f"k_blocks must be a number greater than 1, got {k_blocks:g}")
    conf = check_conf(conf)
    xi, sigma, mu = (float(fit.par_ests[k]) for k in ("xi", "sigma", "mu"))
    pp = 1 / k_blocks
    data = np.asarray(fit.data, dtype=float)
    if legacy:
        v = mu + (sigma / xi) * ((-math.log(1 - pp)) ** (-xi) - 1)
        overallmax = -fit.nllh_final
        theta0 = [0.01, _sigma0(data)]
        tmp = [float(t) for t in data]
        rl = [v * c for c in _RL_GRID]
        parmax = [-nmmin(lambda th: _rl_pll_legacy(th, tmp, pp, r), theta0).value for r in rl]
        lower, upper = grid_interval(rl, parmax, overallmax, conf, keep_conf=0.9999)
        return CIResult(v, lower, upper, conf, "likelihood", max_loglik=overallmax,
                        profile=pd.DataFrame({"x": rl, "loglik": parmax}))

    v = _return_level(xi, mu, sigma, pp)
    yp = -math.log(1 - pp)

    def nll_given(z):
        def f(theta):
            x, s = float(theta[0]), float(theta[1])
            if s <= 0:
                return math.inf
            m = z + s * math.log(yp) if x == 0 else z - s * (yp ** (-x) - 1) / x
            return _gev_nll((x, s, m), data)
        return f

    sigma0 = _sigma0(data)
    prof = Profile(nll_given, [xi, sigma], fallback_starts=([0.1, sigma0], [0.01, sigma0],
                                                            [-0.1, sigma0]))
    # the delta-method standard error sizes the bracketing steps
    eps = 1e-6
    grad = np.array([
        (_return_level(xi + eps, mu, sigma, pp) - _return_level(xi - eps, mu, sigma, pp)) / (2 * eps),
        (_return_level(xi, mu, sigma + eps, pp) - _return_level(xi, mu, sigma - eps, pp)) / (2 * eps),
        1.0])
    var = float(grad @ fit.varcov @ grad)
    return profile_ci(prof, v, -_gev_nll((xi, sigma, mu), data), conf,
                      math.sqrt(var) if var > 0 else math.nan,
                      fallback_step=max(abs(v), sigma) * 0.1,
                      display_points=[v * c for c in _RL_GRID])  # evir's grid, for drawing
