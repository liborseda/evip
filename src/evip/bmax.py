"""Block maxima: GEV and Gumbel fits and return levels (evir ``bmax.R``)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from ._optim import ConvergenceMixin, minimize_nll, nmmin, ses_from, summary_table
from ._profile import CIResult, Profile, grid_interval, profile_ci
from ._rcompat import r_mean, r_pow, r_sum, r_var
from ._validate import (
    MIN_MAXIMA_GEV,
    MIN_MAXIMA_GUMBEL,
    RELIABLE_MAXIMA,
    check_conf,
    check_count,
    finite_values,
    warn,
    warn_irregular,
    warn_small,
)
from .utils import as_series, block_maxima

if TYPE_CHECKING:
    from matplotlib.axes import Axes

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
        what = ("observations" if self.block is None else
                f"block maxima (block = {self.block!r}, {self.n_all} raw observations)")
        lines = [f"{self.dist.upper()} fit to {self.n} {what}",
                 *summary_table(self.par_ests, self.par_ses),
                 (f"neg. log-likelihood {self.nllh_final:.6f}; "
                  f"convergence code {self.convergence}")]
        return "\n".join(lines)

    def residuals(self) -> np.ndarray:
        """``(1 + xi (x - mu) / sigma)^(-1/xi)`` (``exp(-(x - mu) / sigma)`` for a
        Gumbel fit): Exp(1) if the model fits."""
        pe = self.par_ests
        xi = float(pe["xi"]) if "xi" in pe.index else 0.0
        z = (self.data - float(pe["mu"])) / float(pe["sigma"])
        return np.exp(-z) if xi == 0 else np.exp(-np.log1p(xi * z) / xi)

    def plot(self, which: str = "residuals", **kwargs) -> Axes:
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
            warn(f"final group contains only {lengths[-1]} observations")
    if not legacy:
        x = finite_values(x, "block maxima")
    minimum = 2 if legacy else (MIN_MAXIMA_GEV if dist == "gev" else MIN_MAXIMA_GUMBEL)
    detail = "" if n_all is None else f" ({n_all} observations, block={block!r})"
    check_count(x.size, minimum, f"{dist.upper()} fit to block maxima", detail)
    if np.ptp(x) == 0:
        raise ValueError("all block maxima are equal; the distribution cannot be fitted")
    if dist == "gev" and not legacy:
        warn_small(x.size, RELIABLE_MAXIMA, "block maxima")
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
    # evir's code with R's arithmetic: libm log and pow, long-double sums
    xi, sigma, mu = (float(t) for t in theta)
    try:
        y = [1 + (xi * (t - mu)) / sigma for t in x]
        if sigma < 0 or min(y) < 0:
            return 1e6
        term1 = len(y) * math.log(sigma)
        term2 = r_sum([(1 + 1 / xi) * math.log(v) for v in y])
        term3 = r_sum([r_pow(v, -1 / xi) for v in y])
    except (ValueError, ZeroDivisionError):
        return math.nan
    return term1 + term2 + term3


def _gumbel_nll(theta, x):
    return _gev_nll((0.0, *theta), x)


def _gumbel_nll_legacy(theta, x):
    sigma, mu = (float(t) for t in theta)
    if sigma < 0:
        return 1e6
    try:
        y = [(t - mu) / sigma for t in x]
        return len(y) * math.log(sigma) + r_sum(y) + r_sum([math.exp(-v) for v in y])
    except (ValueError, ZeroDivisionError, OverflowError):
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
    4 maxima are needed, with a :class:`~evip.SmallSampleWarning` below 15;
    ξ < −0.5 warns that the standard errors are not valid (B22).
    ``legacy=True`` reproduces evir (``docs/differences.md``).
    """
    x, n_all = _maxima(data, block, "gev", legacy, warn_partial=not legacy)
    sigma0 = _sigma0(x)
    nll = _gev_nll_legacy if legacy else _gev_nll
    res, varcov = minimize_nll(lambda th: nll(th, x), [0.1, sigma0, r_mean(x) - _EULER * sigma0],
                               legacy=legacy, control=control,
                               scale=lambda th: (1, th[1], th[1]))
    if not legacy:
        warn_irregular(res.par[0])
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
                               legacy=legacy, control=control, scale=lambda th: (th[0], th[0]))
    return _result(x, n_all, block, legacy, "gumbel", ["sigma", "mu"], res, varcov)


# ------------------------------------------------------------- return levels
_RL_GRID = (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1, 1.1, 1.2, 1.25, 1.5, 1.75, 2,
            2.25, 2.5, 2.75, 3, 3.25, 3.5, 4.5)
RL_KEEP_CONF = 0.9999  # evir drops grid points below this profile cut-off, then splines


def _rl_pll_legacy(theta, x, pp, rl):
    # evir's profile likelihood: the GEV likelihood with mu given by the return level
    xi, sigma = float(theta[0]), float(theta[1])
    try:
        mu = rl + (sigma * (1 - r_pow(-math.log(1 - pp), -xi))) / xi
    except ZeroDivisionError:
        return math.nan
    return _gev_nll_legacy((xi, sigma, mu), x)


def _return_level(xi, mu, sigma, pp):
    """The (1 - pp) quantile of the GEV, exceeded on average once in 1/pp blocks
    (evir's ``qgev``; ``inf`` where the power overflows)."""
    yp = -math.log(1 - pp)
    return mu - sigma * math.log(yp) if xi == 0 else mu + (sigma / xi) * (r_pow(yp, -xi) - 1)


def rlevel_gev(fit: GEVFit, k_blocks: float = 20, conf: float = 0.95, *,
               legacy: bool = False) -> CIResult:
    """The ``k_blocks`` return level (exceeded on average once in ``k_blocks``
    blocks) of a GEV fit, with a profile-likelihood interval.

    evip solves for the endpoints; evir reads them off a spline through the
    grid ``v * (0.5, …, 4.5)`` around the estimate ``v`` (B7), which
    ``legacy=True`` reproduces.
    """
    if "xi" not in fit.par_ests.index:
        raise ValueError("Use this function after a GEV rather than a Gumbel fit")
    k_blocks = float(k_blocks)
    if not (math.isfinite(k_blocks) and k_blocks > 1):
        raise ValueError(f"k_blocks must be a number greater than 1, got {k_blocks:g}")
    conf = check_conf(conf)
    xi, sigma, mu = (float(fit.par_ests[k]) for k in ("xi", "sigma", "mu"))
    pp = 1 / k_blocks
    data = np.asarray(fit.data, dtype=float)
    v = _return_level(xi, mu, sigma, pp)
    if legacy:
        overallmax = -fit.nllh_final
        theta0 = [0.01, _sigma0(data)]
        tmp = [float(t) for t in data]
        rl = [v * c for c in _RL_GRID]
        parmax = [-nmmin(lambda th: _rl_pll_legacy(th, tmp, pp, r), theta0).value for r in rl]
        lower, upper = grid_interval(rl, parmax, overallmax, conf, keep_conf=RL_KEEP_CONF)
        return CIResult(v, lower, upper, conf, "likelihood", max_loglik=overallmax,
                        profile=pd.DataFrame({"x": rl, "loglik": parmax}))

    def nll_given(z):  # the location given by the return level z
        return lambda th: _gev_nll((th[0], th[1], z - _return_level(th[0], 0.0, th[1], pp)), data)

    sigma0 = _sigma0(data)
    prof = Profile(nll_given, [xi, sigma], scale=lambda th: (1, th[1]),
                   fallback_starts=([0.1, sigma0], [0.01, sigma0], [-0.1, sigma0]))
    # the delta-method standard error sizes the bracketing steps (v is linear in sigma)
    eps = 1e-6
    up, down = (_return_level(xi + e, mu, sigma, pp) for e in (eps, -eps))
    grad = np.array([(up - down) / (2 * eps), (v - mu) / sigma, 1.0])
    var = float(grad @ fit.varcov @ grad)
    return profile_ci(prof, v, -_gev_nll((xi, sigma, mu), data), conf,
                      math.sqrt(var) if var > 0 else math.nan,
                      fallback_step=max(abs(v), sigma) * 0.1,
                      display_points=[v * c for c in _RL_GRID])  # evir's grid, for drawing
