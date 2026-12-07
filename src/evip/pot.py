"""Peaks over thresholds: GPD fitting and tail risk measures (evir ``pot.R``).

``gpd.q``, ``gpd.sfall``, ``shape``, ``quant``, ``tailplot`` and ``plot.gpd``
follow in later phases.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ._optim import invert_hessian, minimize_nll, ses_from
from ._rcompat import r_mean, r_var
from .utils import findthresh

__all__ = ["GPDFit", "gpd", "riskmeasures"]


@dataclass
class GPDFit:
    """Result of :func:`gpd` (evir class ``"gpd"``)."""

    n: int
    data: np.ndarray  # the exceedances (not the excesses), in data order
    threshold: float
    p_less_thresh: float
    n_exceed: int
    method: str
    par_ests: pd.Series  # xi, beta
    par_ses: pd.Series
    varcov: np.ndarray
    information: str
    converged: int | None
    nllh_final: float
    legacy: bool = False

    def summary(self) -> str:
        lines = [f"GPD fit ({self.method}, {self.information} information): "
                 f"{self.n_exceed} exceedances of threshold {self.threshold:g} "
                 f"out of {self.n} observations",
                 f"{'':8s}{'estimate':>14s}{'std.err':>14s}"]
        for k in self.par_ests.index:
            lines.append(f"{k:8s}{self.par_ests[k]:14.6g}{self.par_ses[k]:14.6g}")
        if self.method == "ml":
            lines.append(f"neg. log-likelihood {self.nllh_final:.6f}; "
                         f"convergence code {self.converged}")
        return "\n".join(lines)

    __str__ = summary


def _gpd_nll(theta, excess):
    xi, beta = theta
    if beta <= 0:
        return math.inf
    z = xi * excess / beta
    if z.min() <= -1:
        return math.inf
    if xi == 0:
        return excess.size * math.log(beta) + excess.sum() / beta
    return excess.size * math.log(beta) + (1 + 1 / xi) * np.log1p(z).sum()


def _gpd_nll_legacy(theta, excess):
    # evir's code with R's scalar maths (libm log, exactly rounded sum)
    xi, beta = (float(t) for t in theta)
    with np.errstate(divide="ignore"):
        bound = -beta / xi if xi != 0 else -math.copysign(math.inf, beta)
    if beta <= 0 or (xi <= 0 and max(excess) > bound):
        return 1e6
    try:
        y = [math.log(1 + (xi * t) / beta) / xi for t in excess]
    except (ValueError, ZeroDivisionError):
        return math.nan
    return len(y) * math.log(beta) + (1 + xi) * math.fsum(y)


def gpd(data, threshold: float | None = None, nextremes: int | None = None,
        method: str = "ml", information: str = "observed", *,
        legacy: bool = False, control: dict | None = None) -> GPDFit:
    """Fit the generalized Pareto distribution to the excesses over a threshold.

    Give either ``threshold`` or ``nextremes`` (the number of upper order
    statistics to use; the threshold then comes from :func:`findthresh`).

    method
        ``"ml"`` (maximum likelihood) or ``"pwm"`` (probability-weighted
        moments, Hosking & Wallis).
    information
        For ML standard errors: ``"observed"`` (numerical Hessian, as R's
        ``optimHess``) or ``"expected"`` (Fisher information formulas).
        PWM always uses its own asymptotic (expected) covariance.
    legacy
        Reproduce evir: R's default optimiser tolerance and evir's likelihood
        (which excludes ξ = 0 exactly).
    control
        Nelder–Mead settings, as ``optim(control = )``.

    NaNs in ``data`` are dropped.
    """
    x = np.asarray(data, dtype=float).ravel()
    x = x[~np.isnan(x)]
    n = x.size
    if (threshold is None) == (nextremes is None):
        raise ValueError("Enter EITHER a threshold or the number of upper extremes")
    if nextremes is not None:
        threshold = findthresh(x, nextremes)
    threshold = float(threshold)
    exceedances = x[x > threshold]
    excess = exceedances - threshold
    nu = excess.size
    if nu < 2:
        raise ValueError(f"only {nu} exceedances of threshold {threshold}")
    xbar = r_mean(excess)
    if method not in ("ml", "pwm"):
        raise ValueError("method must be 'ml' or 'pwm'")
    if information not in ("observed", "expected"):
        raise ValueError("information must be 'observed' or 'expected'")

    if method == "ml":
        s2 = r_var(excess)
        xi0 = -0.5 * (((xbar * xbar) / s2) - 1)
        beta0 = 0.5 * xbar * (((xbar * xbar) / s2) + 1)
        nll = _gpd_nll_legacy if legacy else _gpd_nll
        res, hess = minimize_nll(lambda th: nll(th, excess), [xi0, beta0],
                                 legacy=legacy, control=control,
                                 hessian=(information == "observed"))
        par = res.par
        converged, nllh = res.convergence, res.value
        if information == "observed":
            varcov = invert_hessian(hess) if hess is not None else np.full((2, 2), np.nan)
        else:
            xi, beta = par
            one = (1 + xi) ** 2 / nu
            two = (2 * (1 + xi) * beta ** 2) / nu
            cov = -((1 + xi) * beta) / nu
            varcov = np.array([[one, cov], [cov, two]])
    else:
        a0 = xbar
        gamma, delta = -0.35, 0.0
        pvec = (np.arange(1, nu + 1) + gamma) / (nu + delta)
        a1 = r_mean(np.sort(excess) * (1 - pvec))
        xi = 2 - a0 / (a0 - 2 * a1)
        beta = (2 * a0 * a1) / (a0 - 2 * a1)
        par = np.array([xi, beta])
        denom = nu * (1 - 2 * xi) * (3 - 2 * xi)
        if xi > 0.5:
            denom = math.nan
            warnings.warn("Asymptotic standard errors not available for PWM method "
                          "when xi > 0.5", RuntimeWarning, stacklevel=2)
        one = (1 - xi) * (1 - xi + 2 * xi ** 2) * (2 - xi) ** 2
        two = (7 - 18 * xi + 11 * xi ** 2 - 2 * xi ** 3) * beta ** 2
        cov = beta * (2 - xi) * (2 - 6 * xi + 7 * xi ** 2 - 2 * xi ** 3)
        varcov = np.array([[one, cov], [cov, two]]) / denom
        information = "expected"
        converged, nllh = None, math.nan

    names = ["xi", "beta"]
    return GPDFit(n=n, data=exceedances, threshold=threshold,
                  p_less_thresh=1 - nu / n, n_exceed=nu, method=method,
                  par_ests=pd.Series(par, index=names),
                  par_ses=pd.Series(ses_from(varcov), index=names),
                  varcov=varcov, information=information, converged=converged,
                  nllh_final=nllh, legacy=legacy)


def riskmeasures(fit, p) -> pd.DataFrame:
    """Tail quantiles (VaR) and expected shortfall from a GPD tail fit.

    Uses the tail estimator ``1 - F(x) ≈ (1 - p_less_thresh) (1 - G(x - u))``.
    Returns a DataFrame with columns ``p``, ``quantile`` and ``sfall``.

    Differences from evir: ξ = 0 uses the exponential limit, and the expected
    shortfall is ``inf`` for ξ ≥ 1, where it does not exist (evir returns a
    negative number). A warning is issued for ``p <= p_less_thresh``, where
    the estimate extrapolates below the threshold.
    """
    p = np.atleast_1d(np.asarray(p, dtype=float))
    u = float(fit.threshold)
    xi = float(fit.par_ests["xi"])
    beta = float(fit.par_ests["beta"])
    lam = 1 / (1 - fit.p_less_thresh)
    if np.any(p <= fit.p_less_thresh):
        warnings.warn("p at or below the threshold probability; the tail estimator "
                      "is not valid there", RuntimeWarning, stacklevel=2)
    a = lam * (1 - p)
    q = u - beta * np.log(a) if xi == 0 else u + (beta * (a ** (-xi) - 1)) / xi
    with np.errstate(divide="ignore"):
        es = np.full_like(q, math.inf) if xi >= 1 else (q + beta - xi * u) / (1 - xi)
    return pd.DataFrame({"p": p, "quantile": q, "sfall": es})
