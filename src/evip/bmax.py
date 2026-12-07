"""Block maxima: GEV and Gumbel fits (evir ``bmax.R``).

``rlevel.gev`` (profile-likelihood return levels) and the residual plots
follow in later phases.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ._optim import invert_hessian, minimize_nll, ses_from
from ._rcompat import r_mean, r_var
from .utils import as_series, block_maxima

__all__ = ["GEVFit", "gev", "gumbel"]

_EULER = 0.57722  # the constant evir uses for the moment starting values


@dataclass
class GEVFit:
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
    converged: int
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
                     f"convergence code {self.converged}")
        return "\n".join(lines)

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
    calendar blocks keep chronological order. See ``docs/differences.md``.
    """
    x, n_all = _maxima(data, block, legacy, warn_partial=not legacy)
    x = np.asarray(x, dtype=float)
    sigma0, mu0 = _start(x)
    nll = _gev_nll_legacy if legacy else _gev_nll
    res, hess = minimize_nll(lambda th: nll(th, x), [0.1, sigma0, mu0],
                             legacy=legacy, control=control)
    varcov = invert_hessian(hess) if hess is not None else np.full((3, 3), np.nan)
    names = ["xi", "sigma", "mu"]
    return GEVFit(n_all=n_all, n=x.size, data=x, block=block,
                  par_ests=pd.Series(res.par, index=names),
                  par_ses=pd.Series(ses_from(varcov), index=names),
                  varcov=varcov, converged=res.convergence, nllh_final=res.value,
                  legacy=legacy, dist="gev")


def gumbel(data, block: int | str | None = None, *, legacy: bool = False,
           control: dict | None = None) -> GEVFit:
    """Fit the Gumbel distribution (GEV with ξ = 0) by maximum likelihood.

    Same arguments as :func:`gev`. evir's ``gumbel`` accepts only a numeric
    block size; evip also allows calendar periods.
    """
    x, n_all = _maxima(data, block, legacy, warn_partial=True)
    x = np.asarray(x, dtype=float)
    sigma0, mu0 = _start(x)
    nll = _gumbel_nll_legacy if legacy else _gumbel_nll
    res, hess = minimize_nll(lambda th: nll(th, x), [sigma0, mu0],
                             legacy=legacy, control=control)
    varcov = invert_hessian(hess) if hess is not None else np.full((2, 2), np.nan)
    names = ["sigma", "mu"]
    return GEVFit(n_all=n_all, n=x.size, data=x, block=block,
                  par_ests=pd.Series(res.par, index=names),
                  par_ses=pd.Series(ses_from(varcov), index=names),
                  varcov=varcov, converged=res.convergence, nllh_final=res.value,
                  legacy=legacy, dist="gumbel")
