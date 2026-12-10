"""Peaks over thresholds: GPD fits, tail quantiles and expected shortfall with
confidence intervals, threshold sweeps (evir ``pot.R``; the module is named
``tails`` so that ``evip.pot`` can be the point-process fit)."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy import stats

from ._optim import ConvergenceMixin, minimize_nll, ses_from, summary_table, vmmin
from ._profile import CIResult, Profile, grid_interval, profile_ci
from ._rcompat import r_log, r_mean, r_pow, r_sum, r_var, seq_length
from ._validate import (
    MIN_EXCEEDANCES_GPD,
    RELIABLE_EXCEEDANCES,
    SmallSampleWarning,
    check_choice,
    check_conf,
    check_count,
    check_prob,
    finite_values,
    warn,
    warn_irregular,
    warn_small,
)
from .utils import findthresh

if TYPE_CHECKING:
    from matplotlib.axes import Axes

__all__ = ["GPDFit", "gpd", "riskmeasures", "shape", "quant", "gpd_q", "gpd_sfall"]


@dataclass
class GPDFit(ConvergenceMixin):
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
    convergence: int | None  # R's optim code (0 = success); None for PWM
    nllh_final: float
    legacy: bool = False

    def summary(self) -> str:
        lines = [(f"GPD fit ({self.method}, {self.information} information): "
                  f"{self.n_exceed} exceedances of threshold {self.threshold:g} "
                  f"out of {self.n} observations"),
                 *summary_table(self.par_ests, self.par_ses)]
        if self.method == "ml":
            lines.append(f"neg. log-likelihood {self.nllh_final:.6f}; "
                         f"convergence code {self.convergence}")
        return "\n".join(lines)

    def residuals(self) -> np.ndarray:
        """``log(1 + xi (x - u) / beta) / xi`` of the exceedances: Exp(1) if the GPD fits."""
        return _gpd_residuals(self.data, self.threshold, self.par_ests)

    def plot(self, which: str = "tail", **kwargs) -> Axes:
        """Draw a diagnostic plot ("excess", "tail", "residuals" or "qq"); needs matplotlib.
        See :func:`evip.plot.plot_gpd`."""
        from .plot import plot_gpd
        return plot_gpd(self, which, **kwargs)

    __str__ = summary


def _gpd_residuals(x, u, par_ests) -> np.ndarray:
    xi, beta = float(par_ests["xi"]), float(par_ests["beta"])
    z = (np.asarray(x, dtype=float) - u) / beta
    return z if xi == 0 else np.log1p(xi * z) / xi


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
    # evir's code with R's arithmetic (libm log, long-double sum); for xi = 0
    # R's -beta/xi is -Inf, so the point is infeasible
    xi, beta = (float(t) for t in theta)
    if beta <= 0 or (xi <= 0 and (xi == 0 or max(excess) > -beta / xi)):
        return 1e6
    y = [r_log(1 + (xi * t) / beta) / xi for t in excess]
    return len(y) * math.log(beta) + (1 + xi) * r_sum(y)


def gpd(data, threshold: float | None = None, nextremes: int | None = None,
        method: str = "ml", information: str = "observed", *,
        legacy: bool = False, control: dict | None = None) -> GPDFit:
    """Fit the generalized Pareto distribution to the excesses over a threshold
    (evir ``gpd``).

    Give either ``threshold`` or ``nextremes``, the number of upper order
    statistics to use. ``method`` is ``"ml"`` or ``"pwm"`` (probability-weighted
    moments); ``information`` (ML standard errors) is ``"observed"`` (R's
    ``optimHess``) or ``"expected"`` (always, for PWM). ``control`` is R's
    ``optim(control = )``.

    NaNs are dropped; at least 3 exceedances are needed, with a
    :class:`~evip.SmallSampleWarning` below 15; an ML fit with ξ < −0.5 warns
    that the standard errors are not valid (B22). ``legacy=True`` reproduces
    evir's optimiser path and likelihood.
    """
    check_choice(method, ("ml", "pwm"), "method")
    check_choice(information, ("observed", "expected"), "information")
    if (threshold is None) == (nextremes is None):
        raise ValueError("Enter EITHER a threshold or the number of upper extremes")
    x = finite_values(data, "data")
    n = x.size
    threshold = float(findthresh(x, nextremes) if threshold is None else threshold)
    exceedances = x[x > threshold]
    excess = exceedances - threshold
    nu = excess.size
    check_count(nu, 2 if legacy else MIN_EXCEEDANCES_GPD, "GPD fit needs exceedances",
                f" of threshold {threshold:g}")
    if np.ptp(excess) == 0:
        raise ValueError("all exceedances are equal; the GPD cannot be fitted")
    if method == "ml" and not legacy:
        warn_small(nu, RELIABLE_EXCEEDANCES, "exceedances")
    xbar = r_mean(excess)

    if method == "ml":
        s2 = r_var(excess)
        xi0 = -0.5 * (((xbar * xbar) / s2) - 1)
        beta0 = 0.5 * xbar * (((xbar * xbar) / s2) + 1)
        nll, start = (_gpd_nll_legacy if legacy else _gpd_nll), [xi0, beta0]
        if not legacy and not math.isfinite(_gpd_nll(start, excess)):
            start = [0.0, xbar]  # B19: the moment estimate puts excesses outside the support
        res, varcov = minimize_nll(lambda th: nll(th, excess), start, legacy=legacy,
                                   control=control, hessian=(information == "observed"),
                                   scale=lambda th: (1, th[1]))
        par = res.par
        convergence, nllh = res.convergence, res.value
        if not legacy:
            warn_irregular(par[0])
        if information == "expected":  # R's x^2 is x * x
            xi, beta = (float(v) for v in par)
            one = (1 + xi) * (1 + xi) / nu
            two = (2 * (1 + xi) * (beta * beta)) / nu
            cov = -((1 + xi) * beta) / nu
            varcov = np.array([[one, cov], [cov, two]])
    else:  # probability-weighted moments (Hosking & Wallis)
        a0 = xbar
        a1 = r_mean(np.sort(excess) * (1 - (np.arange(1, nu + 1) - 0.35) / nu))
        xi = 2 - a0 / (a0 - 2 * a1)
        beta = (2 * a0 * a1) / (a0 - 2 * a1)
        par = np.array([xi, beta])
        denom = nu * (1 - 2 * xi) * (3 - 2 * xi)
        if xi > 0.5:
            denom = math.nan
            warn("Asymptotic standard errors not available for PWM method when xi > 0.5",
                 RuntimeWarning)
        xi2 = xi * xi
        one = (1 - xi) * (1 - xi + 2 * xi2) * ((2 - xi) * (2 - xi))
        two = (7 - 18 * xi + 11 * xi2 - 2 * xi ** 3) * (beta * beta)
        cov = beta * (2 - xi) * (2 - 6 * xi + 7 * xi2 - 2 * xi ** 3)
        varcov = np.array([[one, cov], [cov, two]]) / denom
        information = "expected"
        convergence, nllh = None, math.nan

    names = ["xi", "beta"]
    return GPDFit(n=n, data=exceedances, threshold=threshold,
                  p_less_thresh=1 - nu / n, n_exceed=nu, method=method,
                  par_ests=pd.Series(par, index=names),
                  par_ses=pd.Series(ses_from(varcov), index=names),
                  varcov=varcov, information=information, convergence=convergence,
                  nllh_final=nllh, legacy=legacy)


def riskmeasures(fit, p) -> pd.DataFrame:
    """Tail quantiles (VaR) and expected shortfall from a GPD tail fit.

    Uses the tail estimator ``1 - F(x) ≈ (1 - p_less_thresh) (1 - G(x - u))``;
    returns columns ``p``, ``quantile`` and ``sfall``. Unlike evir, ξ = 0 is
    the exponential limit and the shortfall is ``inf`` for ξ ≥ 1 (evir: a
    negative number). ``p <= p_less_thresh`` gives a warning.
    """
    p = np.atleast_1d(check_prob(p))
    u, xi, beta = _params(fit)
    if np.any(p <= fit.p_less_thresh):
        warn("p at or below the threshold probability; the tail estimator is not valid there",
             RuntimeWarning)
    q = u + beta * _g(_tail_a(fit, p, True), xi)
    es = np.full_like(q, math.inf) if xi >= 1 else (q + beta - xi * u) / (1 - xi)
    return pd.DataFrame({"p": p, "quantile": q, "sfall": es})


# ===================================================================== helpers
def _params(fit) -> tuple[float, float, float]:
    """``(u, xi, beta)`` of a GPD tail fit."""
    if not all(hasattr(fit, a) for a in ("threshold", "par_ests", "p_less_thresh", "data")):
        raise TypeError("fit must be a GPD tail fit (gpd or pot result)")
    return float(fit.threshold), float(fit.par_ests["xi"]), float(fit.par_ests["beta"])


def _one_prob(p) -> float:
    if np.ndim(p) != 0:
        raise ValueError("One probability at a time please")
    return float(check_prob(p))


def _g(a, xi):
    """``(a^-xi - 1) / xi`` with its xi -> 0 limit ``-log a``, computed with
    ``expm1`` so it stays accurate for tiny xi."""
    la = np.log(a)
    if xi == 0:
        return -la
    return np.expm1(-xi * la) / xi


def _g_deriv(a, xi):
    """d/dxi of :func:`_g`; limit ``(log a)^2 / 2`` at xi = 0."""
    if xi == 0:
        return np.log(a) ** 2 / 2
    return (-(a ** (-xi) - 1) / xi - a ** (-xi) * np.log(a)) / xi


def _tail_a(fit, p, tail: bool):
    lam = 1 / (1 - fit.p_less_thresh) if tail else 1.0
    return lam * (1 - p)


def _above_threshold(fit, p, tail: bool) -> None:
    if tail and p <= fit.p_less_thresh:
        raise ValueError(f"p must be above p_less_thresh = {fit.p_less_thresh:.6g}: the tail "
                         "estimator gives quantiles above the threshold only")


def _quantile_se(a, xi, beta, varcov):
    """Delta-method standard error of ``u + beta * g(a, xi)``; NaN if the
    variance estimate is negative."""
    g, gd = _g(a, xi), _g_deriv(a, xi)
    var = (g ** 2 * varcov[1, 1] + beta ** 2 * gd ** 2 * varcov[0, 0]
           + 2 * beta * g * gd * varcov[0, 1])
    with np.errstate(invalid="ignore"):
        return np.sqrt(var)


def _g_legacy(a, xi):
    return (r_pow(a, -xi) - 1) / xi


def _quantile_se_legacy(a, xi, beta, varcov, u):
    """evir's delta-method standard error of the quantile, with its bug: ``covar *
    betavar`` in the cross term (B1). It scales by the threshold ``u`` in IEEE
    arithmetic, as R does; a negative or NaN variance raises, where R stops."""
    g = _g_legacy(a, xi)
    gd = (-(r_pow(a, -xi) - 1) / xi - r_pow(a, -xi) * math.log(a)) / xi
    u = np.float64(u)
    with np.errstate(divide="ignore", invalid="ignore"):
        betahat, betavar, covar = beta / u, varcov[1, 1] / (u * u), varcov[0, 1] / u
        qvar = (betavar * (g * g) + varcov[0, 0] * (betahat * betahat) * (gd * gd)
                + 2 * covar * betavar * g * gd)
        if not qvar >= 0:
            raise ValueError("evir's estimate of the quantile variance is negative or NaN "
                             "(it divides by the threshold); use legacy=False")
        return float(u * np.sqrt(qvar))


# ================================================================ shape / quant
def _sweep(data, models, start, end, legacy):
    x = finite_values(data, "data")
    nex = np.trunc(seq_length(min(end, x.size), start, models)).astype(int)
    with warnings.catch_warnings():  # sweeps go down to small k on purpose
        warnings.simplefilter("ignore", SmallSampleWarning)
        warnings.filterwarnings("ignore", "xi = .* < -0.5")
        fits = [gpd(x, nextremes=int(k), information="expected", legacy=legacy) for k in nex]
    return x.size, nex, fits


def shape(data, models: int = 30, start: int = 15, end: int = 500, ci: float = 0.95, *,
          legacy: bool = False) -> pd.DataFrame:
    """GPD shape ξ fitted for a range of thresholds.

    ``models`` fits are made with ``end`` down to ``start`` upper order statistics
    (expected information). Look for a region where ξ is stable. Returns a
    DataFrame with ``exceedances`` (the requested count), ``threshold``,
    ``shape``, ``se``, ``lower`` and ``upper``.
    """
    ci = check_conf(ci, "ci", allow_zero=True)
    _, nex, fits = _sweep(data, models, start, end, legacy)
    xi = np.array([f.par_ests["xi"] for f in fits])
    se = np.array([f.par_ses["xi"] for f in fits])
    qq = stats.norm.ppf(1 - (1 - ci) / 2) if ci else math.nan
    return pd.DataFrame({"exceedances": nex, "threshold": [f.threshold for f in fits],
                         "shape": xi, "se": se, "lower": xi - qq * se, "upper": xi + qq * se})


def quant(data, p: float = 0.99, models: int = 30, start: int = 15, end: int = 500,
          ci: float = 0.95, *, legacy: bool = False) -> pd.DataFrame:
    """Tail quantile estimate at probability ``p`` for a range of thresholds.

    The same sweep as :func:`shape`; columns ``exceedances``, ``threshold``,
    ``qest``, ``se``, ``lower``, ``upper`` (Wald intervals). evir's delta-method
    variance is wrong (B1) and its tail probability ignores ties at the
    threshold (B14); ``legacy=True`` reproduces both.
    """
    p = _one_prob(p)
    ci = check_conf(ci, "ci", allow_zero=True)
    n, nex, fits = _sweep(data, models, start, end, legacy)
    if p < 1 - nex.min() / n:
        warn(f"p is below 1 - start/n = {1 - nex.min() / n:.5g}; estimates extrapolate "
             "below the threshold", RuntimeWarning)
    thresh = np.array([f.threshold for f in fits])
    xi = np.array([f.par_ests["xi"] for f in fits])
    beta = np.array([f.par_ests["beta"] for f in fits])
    if legacy:
        a = (n / nex) * (1 - p)
        qest = thresh + beta * np.array([_g_legacy(ai, xii) for ai, xii in zip(a, xi)])
    else:
        a = np.array([_tail_a(f, p, True) for f in fits])
        qest = thresh + beta * np.array([_g(ai, xii) for ai, xii in zip(a, xi)])
    if ci:
        qq = stats.norm.ppf(1 - (1 - ci) / 2)
        if legacy:
            se = np.array([_quantile_se_legacy(ai, xii, bi, f.varcov, ui)
                           for ai, xii, bi, f, ui in zip(a, xi, beta, fits, thresh)])
        else:
            se = np.array([float(_quantile_se(ai, xii, bi, f.varcov))
                           for ai, xii, bi, f in zip(a, xi, beta, fits)])
        lower, upper = qest - qq * se, qest + qq * se
    else:
        se = lower = upper = np.full(nex.size, np.nan)
    return pd.DataFrame({"exceedances": nex, "threshold": thresh, "qest": qest, "se": se,
                         "lower": lower, "upper": upper})


# ============================================================== gpd_q / gpd_sfall
# evir's profile likelihoods: the GPD likelihood with beta given by xi and the
# quantile (or shortfall) xpi
def _pll_q_legacy(theta, excess, a, u, xpi):
    th = float(theta[0])
    try:
        beta = (th * (xpi - u)) / (r_pow(a, -th) - 1)
    except ZeroDivisionError:
        return math.nan
    return _gpd_nll_legacy((th, beta), excess)


def _pll_s_legacy(theta, excess, a, u, xpi):
    th = float(theta[0])
    try:
        beta = ((1 - th) * (xpi - u)) / (((r_pow(a, -th) - 1) / th) + 1)
    except ZeroDivisionError:
        return math.nan
    return _gpd_nll_legacy((th, beta), excess)


def _legacy_ci(pll, fit, a, est, xmax, extend, conf, like_num) -> CIResult:
    """evir's interval: ``vmmin`` (R's BFGS) at ``like_num`` points from the
    threshold to ``xmax``, then :func:`grid_interval` (B6)."""
    u = fit.threshold
    if not u > 0:  # R: seq() from log(threshold) fails
        raise ValueError("evir's likelihood interval needs a positive threshold (its grid is "
                         "log-spaced from it); use legacy=False")
    xihat = float(fit.par_ests["xi"])
    xmax = _xmax(fit, xmax, extend)
    if not xmax > 0:
        raise ValueError("evir's likelihood interval needs a positive xmax; use legacy=False")
    excess = [float(t) for t in (np.asarray(fit.data, float) - u)]
    xp = [math.exp(v) for v in seq_length(math.log(u), math.log(xmax), like_num)]
    parmax = [-vmmin(lambda th: pll(th, excess, a, u, xpi), [xihat]).value for xpi in xp]
    lmax = -pll([xihat], excess, a, u, est)
    lower, upper = grid_interval(xp, parmax, lmax, conf, keep_conf=0.999)
    return CIResult(est, lower, upper, conf, "likelihood", max_loglik=lmax,
                    profile=pd.DataFrame({"x": xp, "loglik": parmax}))


def _xmax(fit, xmax, extend) -> float:
    """The right edge of evir's plot, where its interval grid ends."""
    return float(np.max(fit.data)) * extend if xmax is None else float(xmax)


def _display_points(fit, u, xmax, extend, like_num):
    """evir's plotting grid (``like_num`` points, log-spaced from the threshold
    to ``xmax``), where the profile is evaluated so that ``CIResult.profile``
    can be drawn; the interval itself does not depend on it."""
    xmax = _xmax(fit, xmax, extend)
    if like_num and xmax > u > 0:
        return [float(z) for z in np.exp(seq_length(math.log(u), math.log(xmax), like_num))[1:]]
    return []


def _tail_ci(fit, a, est, nll_given, fallbacks, ci_p, xmax, extend, like_num) -> CIResult:
    """Profile-likelihood interval (exact endpoints) for a function of the GPD
    parameters of a tail fit. ``nll_given(z)`` is the negative log-likelihood
    as a function of xi alone, with the quantity of interest fixed at ``z``."""
    u, xi, beta = _params(fit)
    lmax = -_gpd_nll((xi, beta), np.asarray(fit.data, float) - u)
    # the quantile's delta-method standard error sizes the bracketing steps
    # (for the expected shortfall too)
    se = float(_quantile_se(a, xi, beta, fit.varcov))
    return profile_ci(Profile(nll_given, [xi], fallback_starts=fallbacks), est, lmax, ci_p, se,
                      fallback_step=(est - u) * 0.1, lower_limit=u,
                      display_points=_display_points(fit, u, xmax, extend, like_num))


def gpd_q(fit, p: float, ci_type: str = "likelihood", ci_p: float = 0.95,
          like_num: int = 50, *, tail: bool = True, xmax: float | None = None,
          extend: float = 1.5, legacy: bool = False) -> CIResult:
    """Tail quantile (VaR) at probability ``p`` with a confidence interval.

    ``tail=True`` gives the quantile of the data's distribution (evir's
    ``tailplot``; ``p`` must exceed ``fit.p_less_thresh``), ``tail=False``
    that of the excess distribution (evir's ``plot.gpd``). ``ci_type`` is
    ``"likelihood"`` (profile likelihood) or ``"wald"`` (delta method,
    :func:`gpd` fits only).

    evip solves for the interval's endpoints; evir reads them off a grid of
    ``like_num`` points up to ``xmax`` (default ``extend * max(data)``), the
    edge of its plot (B6), and its Wald variance is wrong (B1).
    ``legacy=True`` reproduces both.
    """
    p = _one_prob(p)
    ci_p = check_conf(ci_p, "ci_p")
    check_choice(ci_type, ("likelihood", "wald"), "ci_type")
    u, xi, beta = _params(fit)
    a = _tail_a(fit, p, tail)
    if legacy:
        est = u + beta * _g_legacy(a, xi)
    else:
        _above_threshold(fit, p, tail)
        est = u + beta * float(_g(a, xi))

    if ci_type == "wald":
        if not isinstance(fit, GPDFit):
            raise TypeError("Wald method requires model be fitted with gpd (not pot)")
        if legacy:
            se = _quantile_se_legacy(a, xi, beta, fit.varcov, u)
        else:
            se = float(_quantile_se(a, xi, beta, fit.varcov))
        qq = float(stats.norm.ppf(1 - (1 - ci_p) / 2))
        return CIResult(est, est - qq * se, est + qq * se, ci_p, "wald", se=se)

    if legacy:
        return _legacy_ci(_pll_q_legacy, fit, a, est, xmax, extend, ci_p, like_num)

    excess = np.asarray(fit.data, float) - u

    def nll_given(z):
        def f(theta):
            th = float(theta[0])
            g = float(_g(a, th))
            if not g > 0:
                return math.inf
            return _gpd_nll((th, (z - u) / g), excess)
        return f

    return _tail_ci(fit, a, est, nll_given, ([0.1], [0.5], [-0.1], [1.0]), ci_p, xmax, extend,
                    like_num)


def gpd_sfall(fit, p: float, ci_p: float = 0.95, like_num: int = 50, *, tail: bool = True,
              xmax: float | None = None, extend: float = 1.5,
              legacy: bool = False) -> CIResult:
    """Expected shortfall ``(q_p + beta - xi u) / (1 - xi)`` at probability ``p``
    with a profile-likelihood interval; infinite (an error) for ξ ≥ 1. The
    interval differs from evir's as in :func:`gpd_q` (B6).
    """
    p = _one_prob(p)
    ci_p = check_conf(ci_p, "ci_p")
    u, xi, beta = _params(fit)
    a = _tail_a(fit, p, tail)
    if legacy:
        q = u + beta * _g_legacy(a, xi)
        est = q + (beta + xi * (q - u)) / (1 - xi)
        return _legacy_ci(_pll_s_legacy, fit, a, est, xmax, extend, ci_p, like_num)
    _above_threshold(fit, p, tail)
    if xi >= 1:
        raise ValueError(f"expected shortfall is infinite for xi >= 1 (xi = {xi:.4g})")
    q = u + beta * float(_g(a, xi))
    est = q + (beta + xi * (q - u)) / (1 - xi)
    excess = np.asarray(fit.data, float) - u

    def nll_given(z):
        def f(theta):
            th = float(theta[0])
            if th >= 1:
                return math.inf
            g1 = float(_g(a, th)) + 1
            if not g1 > 0:
                return math.inf
            return _gpd_nll((th, (1 - th) * (z - u) / g1), excess)
        return f

    return _tail_ci(fit, a, est, nll_given, ([0.1], [0.5], [-0.1], [0.9]), ci_p, xmax, extend,
                    like_num)
