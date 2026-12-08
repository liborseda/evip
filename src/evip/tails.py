"""Peaks over thresholds: GPD fitting, tail quantiles and expected shortfall
with confidence intervals, and threshold-sensitivity sweeps (evir ``pot.R``;
named ``tails`` here so that ``evip.pot`` can be the point-process function).

The plots (``tailplot``, ``plot.gpd``) follow in phase 7.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ._optim import ConvergenceMixin, invert_hessian, minimize_nll, ses_from
from ._validate import (MIN_EXCEEDANCES_GPD, RELIABLE_EXCEEDANCES, SmallSampleWarning,
                        check_conf, check_count, check_prob, finite_values, warn_small)
from ._profile import CIResult, Profile, bracket_scale, grid_interval, profile_ci
from ._rcompat import r_mean, r_var, seq_length
from scipy import stats

from .utils import findthresh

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
        lines = [f"GPD fit ({self.method}, {self.information} information): "
                 f"{self.n_exceed} exceedances of threshold {self.threshold:g} "
                 f"out of {self.n} observations",
                 f"{'':8s}{'estimate':>14s}{'std.err':>14s}"]
        for k in self.par_ests.index:
            lines.append(f"{k:8s}{self.par_ests[k]:14.6g}{self.par_ses[k]:14.6g}")
        if self.method == "ml":
            lines.append(f"neg. log-likelihood {self.nllh_final:.6f}; "
                         f"convergence code {self.convergence}")
        return "\n".join(lines)

    def plot(self, which: str = "tail", **kwargs):
        """Draw a diagnostic plot ("excess", "tail", "residuals" or "qq"); needs matplotlib.
        See :func:`evip.plot.plot_gpd`."""
        from .plot import plot_gpd
        return plot_gpd(self, which, **kwargs)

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

    NaNs in ``data`` are dropped and infinite values are an error. At least 3
    exceedances are needed (2 with ``legacy=True``), and a
    :class:`~evip.SmallSampleWarning` is given below 15, since the ML fit is
    often degenerate for so few.
    """
    x = finite_values(data, "data")
    n = x.size
    if (threshold is None) == (nextremes is None):
        raise ValueError("Enter EITHER a threshold or the number of upper extremes")
    if nextremes is not None:
        threshold = findthresh(x, nextremes)
    threshold = float(threshold)
    exceedances = x[x > threshold]
    excess = exceedances - threshold
    nu = excess.size
    check_count(nu, 2 if legacy else MIN_EXCEEDANCES_GPD, "GPD fit needs exceedances",
                f" of threshold {threshold:g}")
    if np.ptp(excess) == 0:
        raise ValueError("all exceedances are equal; the GPD cannot be fitted")
    if method == "ml" and not legacy:
        warn_small(nu, RELIABLE_EXCEEDANCES, "exceedances", stacklevel=3)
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
        convergence, nllh = res.convergence, res.value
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

    Uses the tail estimator ``1 - F(x) ≈ (1 - p_less_thresh) (1 - G(x - u))``.
    Returns a DataFrame with columns ``p``, ``quantile`` and ``sfall``.

    Differences from evir: ξ = 0 uses the exponential limit, and the expected
    shortfall is ``inf`` for ξ ≥ 1, where it does not exist (evir returns a
    negative number). A warning is issued for ``p <= p_less_thresh``, where
    the estimate extrapolates below the threshold.
    """
    p = np.atleast_1d(check_prob(p))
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


# ===================================================================== helpers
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


def _quantile_se(a, xi, beta, varcov):
    """Delta-method standard error of ``u + beta * g(a, xi)``."""
    g, gd = _g(a, xi), _g_deriv(a, xi)
    var = (g ** 2 * varcov[1, 1] + beta ** 2 * gd ** 2 * varcov[0, 0]
           + 2 * beta * g * gd * varcov[0, 1])
    return np.sqrt(var) if np.all(var >= 0) else np.where(var >= 0, np.sqrt(np.abs(var)), np.nan)


def _quantile_se_legacy(a, xi, beta, varcov, u):
    """evir's version, with its bug: ``covar * betavar`` in the cross term (B1)."""
    gfunc = lambda a, x: (a ** (-x) - 1) / x
    gderiv = lambda a, x: (-(a ** (-x) - 1) / x - a ** (-x) * np.log(a)) / x
    scaling = u
    betahat = beta / scaling
    xivar = varcov[0, 0]
    betavar = varcov[1, 1] / scaling ** 2
    covar = varcov[0, 1] / scaling
    term1 = betavar * gfunc(a, xi) ** 2
    term2 = xivar * betahat ** 2 * gderiv(a, xi) ** 2
    term3 = 2 * covar * betavar * gfunc(a, xi) * gderiv(a, xi)
    return scaling, term1 + term2 + term3


# ================================================================ shape / quant
def _sweep(data, models, start, end, legacy):
    x = finite_values(data, "data")
    nex = np.trunc(seq_length(min(end, x.size), start, models)).astype(int)
    with warnings.catch_warnings():  # sweeps go down to small k on purpose
        warnings.simplefilter("ignore", SmallSampleWarning)
        fits = [gpd(x, nextremes=int(k), information="expected", legacy=legacy) for k in nex]
    return x, nex, fits


def shape(data, models: int = 30, start: int = 15, end: int = 500, ci: float = 0.95, *,
          legacy: bool = False) -> pd.DataFrame:
    """GPD shape ξ fitted for a range of thresholds.

    ``models`` fits are made with ``end`` down to ``start`` upper order statistics
    (expected information). Look for a region where ξ is stable. Returns a
    DataFrame with ``exceedances`` (the requested count), ``threshold``,
    ``shape``, ``se``, ``lower`` and ``upper``.
    """
    ci = check_conf(ci, "ci", allow_zero=True)
    x, nex, fits = _sweep(data, models, start, end, legacy)
    xi = np.array([f.par_ests["xi"] for f in fits])
    se = np.array([f.par_ses["xi"] for f in fits])
    qq = stats.norm.ppf(1 - (1 - ci) / 2) if ci else math.nan
    return pd.DataFrame({"exceedances": nex, "threshold": [f.threshold for f in fits],
                         "shape": xi, "se": se, "lower": xi - qq * se, "upper": xi + qq * se})


def quant(data, p: float = 0.99, models: int = 30, start: int = 15, end: int = 500,
          ci: float = 0.95, *, legacy: bool = False) -> pd.DataFrame:
    """Tail quantile estimate at probability ``p`` for a range of thresholds.

    The same sweep as :func:`shape`. Returns a DataFrame with ``exceedances``,
    ``threshold``, ``qest``, ``se``, ``lower``, ``upper`` (Wald intervals).

    Differences from evir (``legacy=True`` reproduces evir):

    * B1: evir's delta-method variance has ``betavar`` where ``betahat``
      belongs in the cross term, so every interval is wrong (on ``danish`` at
      p = 0.999 the standard error is about 32% too large).
    * B14: evir uses the *requested* number of exceedances in the tail
      probability ``k/n``. With ties at the threshold the fit uses more
      exceedances than requested; evip uses the actual count.
    """
    if np.ndim(p) != 0:
        raise ValueError("One probability at a time please")
    p = float(check_prob(p))
    ci = check_conf(ci, "ci", allow_zero=True)
    x, nex, fits = _sweep(data, models, start, end, legacy)
    n = x.size
    if p < 1 - nex.min() / n:
        warnings.warn(f"p is below 1 - start/n = {1 - nex.min() / n:.5g}; "
                      "estimates extrapolate below the threshold", RuntimeWarning, stacklevel=2)
    thresh = np.array([f.threshold for f in fits])
    xi = np.array([f.par_ests["xi"] for f in fits])
    beta = np.array([f.par_ests["beta"] for f in fits])
    if legacy:
        a = (n / nex) * (1 - p)
        qest = thresh + beta * (a ** (-xi) - 1) / xi
    else:
        a = np.array([_tail_a(f, p, True) for f in fits])
        qest = thresh + beta * np.array([_g(ai, xii) for ai, xii in zip(a, xi)])
    if ci:
        qq = stats.norm.ppf(1 - (1 - ci) / 2)
        if legacy:
            vc = np.array([f.varcov for f in fits])
            scaling, qvar = _quantile_se_legacy(a, xi, beta, vc.transpose(1, 2, 0), thresh)
            if np.min(qvar) < 0:
                raise FloatingPointError("Conditioning problems lead to estimated negative "
                                         "quantile variance")
            se = scaling * np.sqrt(qvar)
        else:
            se = np.array([float(_quantile_se(ai, xii, bi, f.varcov))
                           for ai, xii, bi, f in zip(a, xi, beta, fits)])
        lower, upper = qest - qq * se, qest + qq * se
    else:
        se = lower = upper = np.full(nex.size, np.nan)
    return pd.DataFrame({"exceedances": nex, "threshold": thresh, "qest": qest, "se": se,
                         "lower": lower, "upper": upper})


# ============================================================== gpd_q / gpd_sfall
def _rpow(x, y):
    """R's ``x^y`` for scalars: overflow gives Inf instead of an exception."""
    try:
        return math.pow(x, y)
    except OverflowError:
        return math.inf
    except ValueError:
        return math.nan


def _pll_q_legacy(theta, tmp, a, u, xpi):
    th = float(theta[0])
    try:
        beta = (th * (xpi - u)) / (_rpow(a, -th) - 1)
    except ZeroDivisionError:
        return math.nan
    if beta <= 0 or (th <= 0 and max(tmp) > -beta / th):
        return 1e6
    try:
        y = [math.log(1 + (th * t) / beta) / th for t in tmp]
    except (ValueError, ZeroDivisionError):
        return math.nan
    return len(y) * math.log(beta) + (1 + th) * math.fsum(y)


def _pll_s_legacy(theta, tmp, a, u, xpi):
    th = float(theta[0])
    try:
        beta = ((1 - th) * (xpi - u)) / (((_rpow(a, -th) - 1) / th) + 1)
    except ZeroDivisionError:
        return math.nan
    if beta <= 0 or (th <= 0 and max(tmp) > -beta / th):
        return 1e6
    try:
        y = [math.log(1 + (th * t) / beta) / th for t in tmp]
    except (ValueError, ZeroDivisionError):
        return math.nan
    return len(y) * math.log(beta) + (1 + th) * math.fsum(y)


def _legacy_profile_grid(pll, fit, a, est, xmax, conf, like_num):
    from ._optim import vmmin
    u = fit.threshold
    xihat = float(fit.par_ests["xi"])
    excess = [float(t) for t in (np.asarray(fit.data, float) - u)]
    lo, hi = math.log(u), math.log(xmax)
    xp = [math.exp(v) for v in seq_length(lo, hi, like_num)]
    parmax = []
    for xpi in xp:
        res = vmmin(lambda th: pll(th, excess, a, u, xpi), [xihat])
        parmax.append(-res.value)
    overallmax = -pll([xihat], excess, a, u, est)
    lower, upper, sx, sy = grid_interval(xp, parmax, overallmax, conf, keep_conf=0.999)
    prof = pd.DataFrame({"x": xp, "loglik": parmax})
    return lower, upper, overallmax, prof


def _display_points(fit, u, xmax, extend, like_num):
    """evir's plotting grid (``like_num`` points, log-spaced from the threshold
    to ``xmax``), where the profile is evaluated so that ``CIResult.profile``
    can be drawn; the interval itself does not depend on it."""
    if xmax is None:
        xmax = float(np.max(np.asarray(fit.data, float))) * extend
    if like_num and xmax > u > 0:
        return [float(z) for z in np.exp(seq_length(math.log(u), math.log(xmax), like_num))[1:]]
    return []


def _tail_ci(fit, a, est, nll_given, fallbacks, ci_p, xmax, extend, like_num) -> CIResult:
    """Profile-likelihood interval (exact endpoints) for a function of the GPD
    parameters of a tail fit. ``nll_given(z)`` is the negative log-likelihood
    as a function of xi alone, with the quantity of interest fixed at ``z``."""
    u = float(fit.threshold)
    xi, beta = float(fit.par_ests["xi"]), float(fit.par_ests["beta"])
    lmax = -_gpd_nll((xi, beta), np.asarray(fit.data, float) - u)
    # delta-method standard error of the quantile; it only sizes the bracketing
    # steps, so it serves the expected shortfall as well
    se = float(_quantile_se(a, xi, beta, fit.varcov)) if np.all(np.isfinite(fit.varcov)) else math.nan
    scale = bracket_scale(se, max(abs(est - u), 1e-8) * 0.1)
    return profile_ci(Profile(nll_given, [xi], fallback_starts=fallbacks), est, lmax, ci_p, scale,
                      lower_limit=u,
                      display_points=_display_points(fit, u, xmax, extend, like_num))


def _check_fit(fit):
    for attr in ("threshold", "par_ests", "p_less_thresh", "data"):
        if not hasattr(fit, attr):
            raise TypeError("fit must be a GPD tail fit (gpd or pot result)")


def gpd_q(fit, p: float, ci_type: str = "likelihood", ci_p: float = 0.95,
          like_num: int = 50, *, tail: bool = True, xmax: float | None = None,
          extend: float = 1.5, legacy: bool = False) -> CIResult:
    """Tail quantile (VaR) at probability ``p`` with a confidence interval.

    ``tail=True`` (evir's ``tailplot`` curve) gives the quantile of the
    underlying distribution via the tail estimator; ``tail=False`` (the
    "excess distribution" panel of evir's ``plot.gpd``) gives the quantile of
    the excess distribution ``F_u``.

    ci_type
        ``"likelihood"`` (profile likelihood, default) or ``"wald"`` (delta
        method, needs a :func:`gpd` fit).

    Differences from evir (``legacy=True`` reproduces evir):

    * B6: evir evaluates the profile likelihood on ``like_num`` points from the
      threshold to the right edge of the plot (``xmax``, default
      ``extend * max(data)``), interpolates and reads the interval off that
      grid. The interval is truncated at ``xmax`` and limited by the grid.
      evip solves for the endpoints exactly; ``xmax`` and ``like_num`` are then
      not used.
    * B1: evir's Wald variance has a wrong cross term (see :func:`quant`).
    * evip also handles ξ = 0 and thresholds ≤ 0 (evir divides by both).
    """
    _check_fit(fit)
    if np.ndim(p) != 0:
        raise ValueError("One probability at a time please")
    p = float(check_prob(p))
    ci_p = check_conf(ci_p, "ci_p")
    if ci_type not in ("likelihood", "wald"):
        raise ValueError("ci_type must be 'likelihood' or 'wald'")
    u = float(fit.threshold)
    xi, beta = float(fit.par_ests["xi"]), float(fit.par_ests["beta"])
    a = _tail_a(fit, p, tail)
    if legacy:
        est = u + beta * ((a ** (-xi) - 1) / xi)
    else:
        est = u + beta * float(_g(a, xi))
    qq = stats.norm.ppf(1 - (1 - ci_p) / 2)

    if ci_type == "wald":
        if not isinstance(fit, GPDFit):
            raise TypeError("Wald method requires model be fitted with gpd (not pot)")
        if legacy:
            scaling, qvar = _quantile_se_legacy(a, xi, beta, fit.varcov, u)
            if qvar < 0:
                raise FloatingPointError("Negative estimate of quantile variance")
            se = scaling * math.sqrt(qvar)
        else:
            se = float(_quantile_se(a, xi, beta, fit.varcov))
        return CIResult(est, est - qq * se, est + qq * se, ci_p, "wald", se=se)

    if legacy:
        xmax = max(np.asarray(fit.data, float)) * extend if xmax is None else xmax
        lower, upper, lmax, prof = _legacy_profile_grid(_pll_q_legacy, fit, a, est, xmax,
                                                        ci_p, like_num)
        return CIResult(est, lower, upper, ci_p, "likelihood", max_loglik=lmax, profile=prof)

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
    """Expected shortfall at probability ``p`` with a profile-likelihood interval.

    ``ES_p = (q_p + beta - xi u) / (1 - xi)``, finite only for ξ < 1 (evip
    raises ``ValueError`` otherwise). Same differences from evir as
    :func:`gpd_q` (B6).
    """
    _check_fit(fit)
    if np.ndim(p) != 0:
        raise ValueError("One probability at a time please")
    p = float(check_prob(p))
    ci_p = check_conf(ci_p, "ci_p")
    u = float(fit.threshold)
    xi, beta = float(fit.par_ests["xi"]), float(fit.par_ests["beta"])
    a = _tail_a(fit, p, tail)
    if legacy:
        q = u + beta * ((a ** (-xi) - 1) / xi)
        est = q + (beta + xi * (q - u)) / (1 - xi)
        xmax = max(np.asarray(fit.data, float)) * extend if xmax is None else xmax
        lower, upper, lmax, prof = _legacy_profile_grid(_pll_s_legacy, fit, a, est, xmax,
                                                        ci_p, like_num)
        return CIResult(est, lower, upper, ci_p, "likelihood", max_loglik=lmax, profile=prof)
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
