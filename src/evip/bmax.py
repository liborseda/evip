"""Block maxima: GEV and Gumbel fits and return levels (evir ``bmax.R``).

The residual plots follow in phase 7.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ._optim import ConvergenceMixin, invert_hessian, minimize_nll, nmmin, ses_from
from ._profile import CIResult, Profile, grid_interval, root_interval
from ._rcompat import r_mean, r_var
from ._validate import (MIN_MAXIMA_GEV, MIN_MAXIMA_GUMBEL, RELIABLE_MAXIMA, check_conf,
                        check_count, check_k_blocks, finite_values, warn_small)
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
    dist: str = field(default="gev")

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


def _maxima(data, block, legacy, warn_partial):
    if block is None:
        s = as_series(data)
        return s.to_numpy(), None
    n_all = len(as_series(data))
    maxima, lengths = block_maxima(data, block, legacy=legacy)
    if warn_partial and not isinstance(block, str) and lengths[-1] < block:
        warnings.warn(f"final group contains only {lengths[-1]} observations",
                      UserWarning, stacklevel=3)
    return maxima, n_all


def _checked_maxima(x, n_all, block, dist, legacy):
    """The maxima to fit: NaN dropped (not with ``legacy``, where R fails), then checked."""
    x = np.asarray(x, dtype=float)
    if not legacy:
        x = finite_values(x, "block maxima")
    minimum = 2 if legacy else (MIN_MAXIMA_GEV if dist == "gev" else MIN_MAXIMA_GUMBEL)
    detail = "" if n_all is None else f" ({n_all} observations, block={block!r})"
    check_count(x.size, minimum, f"{dist.upper()} fit to block maxima", detail)
    if np.ptp(x) == 0:
        raise ValueError("all block maxima are equal; the distribution cannot be fitted")
    if dist == "gev" and not legacy:
        warn_small(x.size, RELIABLE_MAXIMA, "block maxima", stacklevel=4)
    return x


def _start(x):
    sigma0 = math.sqrt(6 * r_var(x)) / math.pi
    mu0 = r_mean(x) - _EULER * sigma0
    return sigma0, mu0


# ------------------------------------------------------------ likelihoods
def _gev_nll(theta, x):
    xi, sigma, mu = theta
    if sigma <= 0:
        return math.inf
    z = (x - mu) / sigma
    if xi == 0:
        return x.size * math.log(sigma) + z.sum() + np.exp(-z).sum()
    y = 1 + xi * z
    if y.min() <= 0:
        return math.inf
    ly = np.log1p(xi * z)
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
    sigma, mu = theta
    if sigma <= 0:
        return math.inf
    z = (x - mu) / sigma
    return x.size * math.log(sigma) + z.sum() + np.exp(-z).sum()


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
def gev(data, block: int | str | None = None, *, legacy: bool = False,
        control: dict | None = None) -> GEVFit:
    """Fit the GEV by maximum likelihood (evir ``gev``).

    Parameters
    ----------
    data
        Observations: block maxima if ``block`` is None, otherwise the raw
        series (a Series with a ``DatetimeIndex`` for calendar blocks).
    block
        Block size (number of observations) or ``"semester"``,
        ``"quarter"``, ``"month"``, ``"year"``.
    legacy
        Reproduce evir: R's default optimiser tolerance, evir's likelihood
        (no ξ = 0 case, ``sigma = 0`` allowed), evir's block order and no
        warning for a short last block.
    control
        Nelder–Mead settings (``reltol``, ``abstol``, ``maxit``, ...) as in
        ``optim(control = )``.

    Differences from evir by default: the optimum is found to high accuracy,
    a short final block triggers a warning (as ``gumbel`` already does), and
    calendar blocks keep chronological order. NaNs are ignored; at least 4
    block maxima are needed (2 with ``legacy=True``) and a
    :class:`~evip.SmallSampleWarning` is given below 15, since the likelihood is
    often degenerate for so few. See ``docs/differences.md``.
    """
    x, n_all = _maxima(data, block, legacy, warn_partial=not legacy)
    x = _checked_maxima(x, n_all, block, "gev", legacy)
    sigma0, mu0 = _start(x)
    nll = _gev_nll_legacy if legacy else _gev_nll
    res, hess = minimize_nll(lambda th: nll(th, x), [0.1, sigma0, mu0],
                             legacy=legacy, control=control)
    varcov = invert_hessian(hess) if hess is not None else np.full((3, 3), np.nan)
    names = ["xi", "sigma", "mu"]
    return GEVFit(n_all=n_all, n=x.size, data=x, block=block,
                  par_ests=pd.Series(res.par, index=names),
                  par_ses=pd.Series(ses_from(varcov), index=names),
                  varcov=varcov, convergence=res.convergence, nllh_final=res.value,
                  legacy=legacy, dist="gev")


def gumbel(data, block: int | str | None = None, *, legacy: bool = False,
           control: dict | None = None) -> GEVFit:
    """Fit the Gumbel distribution (GEV with ξ = 0) by maximum likelihood.

    Same arguments as :func:`gev`. evir's ``gumbel`` accepts only a numeric
    block size; evip also allows calendar periods.
    """
    x, n_all = _maxima(data, block, legacy, warn_partial=True)
    x = _checked_maxima(x, n_all, block, "gumbel", legacy)
    sigma0, mu0 = _start(x)
    nll = _gumbel_nll_legacy if legacy else _gumbel_nll
    res, hess = minimize_nll(lambda th: nll(th, x), [sigma0, mu0],
                             legacy=legacy, control=control)
    varcov = invert_hessian(hess) if hess is not None else np.full((2, 2), np.nan)
    names = ["sigma", "mu"]
    return GEVFit(n_all=n_all, n=x.size, data=x, block=block,
                  par_ests=pd.Series(res.par, index=names),
                  par_ses=pd.Series(ses_from(varcov), index=names),
                  varcov=varcov, convergence=res.convergence, nllh_final=res.value,
                  legacy=legacy, dist="gumbel")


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
    """The ``k_blocks`` return level of a GEV fit with a profile-likelihood interval.

    The return level is the level exceeded on average once every ``k_blocks``
    blocks (the ``1 - 1/k_blocks`` quantile of the fitted GEV).

    Differences from evir (``legacy=True`` reproduces evir, whose level is
    fixed at 95%; ``conf`` then only sets the cut-off):

    * B7: evir profiles the likelihood on the fixed grid
      ``v * (0.5, 0.6, …, 4.5)`` around the estimate ``v`` and reads the interval
      off a spline through it. The interval can be truncated at ``4.5 v`` or
      coarse, and the grid makes no sense if ``v <= 0``. Each profile point is
      also optimised with R's default tolerance from a fixed start. evip solves
      for the endpoints exactly.
    """
    if fit.dist != "gev" or "xi" not in fit.par_ests.index:
        raise ValueError("Use this function after a GEV rather than a Gumbel fit")
    k_blocks = check_k_blocks(k_blocks)
    conf = check_conf(conf)
    xi, sigma, mu = (float(fit.par_ests[k]) for k in ("xi", "sigma", "mu"))
    pp = 1 / k_blocks
    data = np.asarray(fit.data, dtype=float)
    if legacy:
        v = mu + (sigma / xi) * ((-math.log(1 - pp)) ** (-xi) - 1)
        overallmax = -fit.nllh_final
        theta0 = [0.01, math.sqrt(6 * r_var(data)) / math.pi]
        tmp = [float(t) for t in data]
        rl = [v * c for c in _RL_GRID]
        parmax = [-nmmin(lambda th: _rl_pll_legacy(th, tmp, pp, r), theta0).value for r in rl]
        lower, upper, _, _ = grid_interval(rl, parmax, overallmax, conf, keep_conf=0.9999)
        prof = pd.DataFrame({"x": rl, "loglik": parmax})
        return CIResult(v, lower, upper, conf, "likelihood", max_loglik=overallmax,
                        profile=prof)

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

    sigma0 = math.sqrt(6 * r_var(data)) / math.pi
    prof = Profile(nll_given, [xi, sigma], fallback_starts=([0.1, sigma0], [0.01, sigma0],
                                                            [-0.1, sigma0]))
    lmax = -_gev_nll((xi, sigma, mu), data)
    # delta-method standard error, used only to size the bracketing steps
    eps = 1e-6
    grad = np.array([
        (_return_level(xi + eps, mu, sigma, pp) - _return_level(xi - eps, mu, sigma, pp)) / (2 * eps),
        (_return_level(xi, mu, sigma + eps, pp) - _return_level(xi, mu, sigma - eps, pp)) / (2 * eps),
        1.0])
    var = float(grad @ fit.varcov @ grad) if np.all(np.isfinite(fit.varcov)) else math.nan
    scale = math.sqrt(var) if var > 0 else max(abs(v), sigma) * 0.1
    lower, upper = root_interval(prof, v, lmax, conf, scale)
    for c in _RL_GRID:  # evir's grid, for drawing CIResult.profile
        prof(v * c)
    return CIResult(v, lower, upper, conf, "likelihood", max_loglik=lmax, profile=prof.frame())
