"""Bivariate peaks over thresholds: the censored logistic model of evir's
``gpdbiv`` and the joint/conditional exceedance probabilities of
``interpret.gpdbiv`` (evir ``bvpot.R``).

The model
---------
Each margin is a GPD above its threshold ``u``: for ``y > u``,
``P(Y > y) = λ (1 + ξ (y − u)/σ)^(−1/ξ)`` with ``λ`` the exceedance rate.
Observations are transformed to the unit-Fréchet scale with the tail
approximation ``z = 1 / P(Y > y)`` and the joint distribution above the
thresholds is ``F(x, y) ≈ 1 − V(z1, z2)``, where ``V`` is the logistic
exponent measure ``V(x, y) = (x^(−1/α) + y^(−1/α))^α``, ``0 < α ≤ 1``
(``α = 1``: independence, ``α → 0``: complete dependence). Points below a
threshold are censored at it. This is McNeil's EVIS model, kept as is.

The plot (``plot.gpdbiv``) follows in phase 7.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import optimize

from ._optim import (ConvergenceMixin, invert_hessian, minimize_nll, nmmin, OptimResult,
                     ses_from, vmmin)
from ._rcompat import optimhess
from .tails import GPDFit, _rpow, gpd

__all__ = ["GPDBivFit", "gpdbiv", "interpret_gpdbiv"]


@dataclass
class GPDBivFit(ConvergenceMixin):
    """Result of :func:`gpdbiv` (evir class ``"gpdbiv"``)."""

    n: int
    data1: np.ndarray  # exceedances of u1, in data order
    delta1: np.ndarray  # for each of them: does margin 2 also exceed u2?
    data2: np.ndarray
    delta2: np.ndarray
    u1: float
    ne1: int
    lambda1: float
    u2: float
    ne2: int
    lambda2: float
    alpha: float
    alpha_se: float
    par_ests1: pd.Series  # xi, beta
    par_ses1: pd.Series
    par_ests2: pd.Series
    par_ses2: pd.Series
    convergence: int  # R's optim code (0 = success)
    nllh_final: float
    global_fit: bool
    varcov: np.ndarray  # of alpha, or of (alpha, xi1, beta1, xi2, beta2) if global
    margins: tuple[GPDFit, GPDFit] = field(repr=False)
    dependence: str = "logistic"
    legacy: bool = False

    def dep_func(self, x, y, alpha=None):
        """The logistic exponent measure ``V(x, y)`` (evir ``dep.func``)."""
        a = self.alpha if alpha is None else alpha
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        return (x ** (-1 / a) + y ** (-1 / a)) ** a

    def summary(self) -> str:
        how = ("joint (global) fit" if self.global_fit
               else "dependence fitted with margins fixed at their GPD fits")
        lines = [f"Bivariate GPD, logistic dependence; {how}",
                 f"margin 1: threshold {self.u1:g}, {self.ne1} exceedances (rate {self.lambda1:.6g})",
                 f"margin 2: threshold {self.u2:g}, {self.ne2} exceedances (rate {self.lambda2:.6g})",
                 f"joint exceedances: {int(np.sum(self.delta1))} of {self.n} observations",
                 f"{'':8s}{'estimate':>14s}{'std.err':>14s}",
                 f"{'alpha':8s}{self.alpha:14.6g}{self.alpha_se:14.6g}"]
        for i, (e, s) in enumerate([(self.par_ests1, self.par_ses1),
                                    (self.par_ests2, self.par_ses2)], 1):
            for k in e.index:
                lines.append(f"{k + str(i):8s}{e[k]:14.6g}{s[k]:14.6g}")
        lines.append(f"neg. log-likelihood {self.nllh_final:.6f}; "
                     f"convergence code {self.convergence}")
        return "\n".join(lines)

    def plot(self, which: str = "survival", **kwargs):
        """Draw a diagnostic plot ("data", "joint", "survival", "tail1" or "tail2"); needs matplotlib.
        See :func:`evip.plot.plot_gpdbiv`."""
        from .plot import plot_gpdbiv
        return plot_gpdbiv(self, which, **kwargs)

    __str__ = summary


# ------------------------------------------------------------------ likelihoods
def _log_z(y, u, lam, xi, sigma):
    """log of the Fréchet margin ``z = 1/(λ (1 + ξ(y−u)/σ)^(−1/ξ))``, censored
    at ``u``; ξ = 0 is the exponential limit. NaN outside the support."""
    e = np.maximum(y - u, 0.0) / sigma
    with np.errstate(invalid="ignore", divide="ignore"):
        lt = np.log1p(xi * e) / xi if xi != 0 else e
    return -math.log(lam) + lt


def _bv_nll(alpha, m, d):
    """Negative log-likelihood of the censored logistic model; ``m`` =
    (xi1, sigma1, xi2, sigma2); ``d`` holds the data split by category."""
    xi1, s1, xi2, s2 = m
    if not (0 < alpha < 1) or s1 <= 0 or s2 <= 0:
        return math.inf
    l1, l2 = d["lambda1"], d["lambda2"]
    lz1 = _log_z(d["x1"], d["u1"], l1, xi1, s1)  # all exceedances of u1
    lz2 = _log_z(d["x2"], d["u2"], l2, xi2, s2)
    if not (np.all(np.isfinite(lz1)) and np.all(np.isfinite(lz2))):
        return math.inf
    # log|dz/dy| = −ξ log λ − log σ + (1 − ξ) log z
    lk1 = -xi1 * math.log(l1) - math.log(s1) + (1 - xi1) * lz1
    lk2 = -xi2 * math.log(l2) - math.log(s2) + (1 - xi2) * lz2
    a = alpha

    def log_s(lx, ly):  # log(x^(−1/α) + y^(−1/α))
        return np.logaddexp(-lx / a, -ly / a)

    def log_v1(lx, ly):  # log(−∂V/∂x)
        return -(1 / a + 1) * lx + (a - 1) * log_s(lx, ly)

    def log_v12(lx, ly):  # log(−∂²V/∂x∂y)
        return (math.log1p(-a) - math.log(a) - (1 / a + 1) * (lx + ly)
                + (a - 2) * log_s(lx, ly))

    lc1, lc2 = -math.log(l1), -math.log(l2)  # z at the thresholds
    j1, j2 = d["joint1"], d["joint2"]  # which exceedances are joint
    t3 = lk1[~j1] + log_v1(lz1[~j1], lc2)
    t2 = lk2[~j2] + log_v1(lz2[~j2], lc1)
    t1 = lk1[j1] + lk2[j2] + log_v12(lz1[j1], lz2[j2])
    v0 = math.exp(a * float(np.logaddexp(-lc1 / a, -lc2 / a)))
    if v0 >= 1:
        return math.inf
    t4 = d["n00"] * math.log1p(-v0)
    return -(math.fsum(t1) + math.fsum(t2) + math.fsum(t3) + t4)


def _bv_nll_legacy(alpha, m, d):
    """evir's ``negloglik``, literally, with scalar arithmetic as R does it."""
    xi1, s1, xi2, s2 = (float(v) for v in m)
    alpha = float(alpha)
    if alpha <= 0 or alpha >= 1 or s1 <= 0 or s2 <= 0:
        return 1e6
    l1, l2, u1, u2 = d["lambda1"], d["lambda2"], d["u1"], d["u2"]
    p = _rpow

    def Z(y, u, lam, xi, sig):
        return p(lam, -1) * p(1 + (xi * max(y - u, 0.0)) / sig, 1 / xi)

    def K(y, u, lam, xi, sig):
        return -p(lam, -xi) * p(sig, -1) * p(Z(y, u, lam, xi, sig), 1 - xi)

    def V(x, y):
        return p(p(x, -1 / alpha) + p(y, -1 / alpha), alpha)

    def V1(x, y):
        return -p(x, -(1 / alpha) - 1) * p(p(x, -1 / alpha) + p(y, -1 / alpha), alpha - 1)

    def V2(x, y):
        return (-(alpha - 1) * p(alpha, -1) * p(x * y, -(1 / alpha) - 1)
                * p(p(x, -1 / alpha) + p(y, -1 / alpha), alpha - 2))

    def log(v):
        if v != v or v < 0:
            return math.nan
        return math.log(v) if v > 0 else -math.inf

    try:
        terms = []
        for x, y, e1, e2 in d["exceed_rows"]:
            if e1 and e2:
                t = log(K(x, u1, l1, xi1, s1) * K(y, u2, l2, xi2, s2)
                        * V2(Z(x, u1, l1, xi1, s1), Z(y, u2, l2, xi2, s2)))
            elif e1:
                t = log(K(x, u1, l1, xi1, s1) * V1(Z(x, u1, l1, xi1, s1), p(l2, -1)))
            else:
                t = log(K(y, u2, l2, xi2, s2) * V1(Z(y, u2, l2, xi2, s2), p(l1, -1)))
            terms.append(t)
        t4 = log(1 - V(p(l1, -1), p(l2, -1)))
    except ZeroDivisionError:
        return math.nan
    if any(t != t for t in terms) or t4 != t4:
        return math.nan  # one NaN term makes R's sum NaN
    # R's sum() adds the n terms in data order in a long double accumulator;
    # each censored row contributes t4
    arr = np.full(d["n"], t4)
    arr[d["exceed_idx"]] = terms
    if _LONG_DOUBLE:
        return -float(np.cumsum(arr, dtype=np.longdouble)[-1])
    return -math.fsum(arr) if np.all(np.isfinite(arr)) else -float(np.sum(arr))


_LONG_DOUBLE = np.finfo(np.longdouble).nmant >= 63


# --------------------------------------------------------------------- fitting
def _pair(data1, data2, legacy):
    if (not legacy and isinstance(data1, pd.Series) and isinstance(data2, pd.Series)
            and not data1.index.equals(data2.index)):
        if not (data1.index.is_unique and data2.index.is_unique):
            raise ValueError("data1 and data2 have different, non-unique indexes; "
                             "cannot pair them")
        joined = pd.concat([data1, data2], axis=1, join="inner")
        if len(joined) < max(len(data1), len(data2)):
            warnings.warn(f"data1 and data2 paired on their common index: {len(joined)} "
                          f"of {len(data1)} and {len(data2)} observations", UserWarning,
                          stacklevel=3)
        x1, x2 = joined.iloc[:, 0].to_numpy(float), joined.iloc[:, 1].to_numpy(float)
    else:
        x1 = np.asarray(data1, dtype=float).ravel()
        x2 = np.asarray(data2, dtype=float).ravel()
        if x1.size != x2.size:
            raise ValueError(f"data1 and data2 differ in length ({x1.size} vs {x2.size})")
    if not legacy:
        ok = ~(np.isnan(x1) | np.isnan(x2))
        x1, x2 = x1[ok], x2[ok]
    return x1, x2


def gpdbiv(data1, data2, u1: float | None = None, u2: float | None = None,
           ne1: int | None = None, ne2: int | None = None, global_fit: bool = False,
           method: str | None = None, *, legacy: bool = False,
           control: dict | None = None) -> GPDBivFit:
    """Fit the bivariate POT model with logistic dependence (evir ``gpdbiv``).

    For each margin give either a threshold (``u1``, ``u2``) or a number of
    upper order statistics (``ne1``, ``ne2``). Each margin is first fitted
    with :func:`gpd`. With ``global_fit=False`` (evir's ``global = FALSE``)
    only the dependence parameter ``α`` is then estimated, with the margins
    fixed; ``alpha_se`` then ignores the uncertainty in the margins. With
    ``global_fit=True`` all five parameters are estimated jointly from the
    bivariate likelihood, starting from the marginal fits.

    The two series are paired observation by observation. When both are
    Series with different indexes they are paired on their common index
    (evir pairs by position whatever the dates); pairs with a NaN are dropped.

    method
        ``"BFGS"`` or ``"Nelder-Mead"``: use R's optimiser of that name with
        R's settings (and ``control``). The default, ``None``, is ``"BFGS"``
        when ``legacy=True`` (as evir) and otherwise a tightly converged
        optimiser (bounded Brent search for ``α`` alone; restarted Nelder–Mead
        with relative tolerance 1e-13 for the joint fit) followed by a Hessian
        with relative steps (B11, B15).
    legacy
        Reproduce evir: its likelihood, its marginal fits and R's BFGS path.
    """
    if (ne1 is None) == (u1 is None):
        raise ValueError("Enter EITHER a threshold or the number of upper extremes "
                         "for margin 1")
    if (ne2 is None) == (u2 is None):
        raise ValueError("Enter EITHER a threshold or the number of upper extremes "
                         "for margin 2")
    if method not in (None, "BFGS", "Nelder-Mead"):
        raise ValueError("method must be None, 'BFGS' or 'Nelder-Mead'")
    x1, x2 = _pair(data1, data2, legacy)
    n = x1.size
    out1 = gpd(x1, threshold=u1, nextremes=ne1, legacy=legacy)
    out2 = gpd(x2, threshold=u2, nextremes=ne2, legacy=legacy)
    uu = (out1.threshold, out2.threshold)
    e1, e2 = x1 > uu[0], x2 > uu[1]
    lam1, lam2 = e1.sum() / n, e2.sum() / n
    mpar = np.concatenate([out1.par_ests.to_numpy(), out2.par_ests.to_numpy()])
    both = e1 & e2
    d = {"u1": uu[0], "u2": uu[1], "lambda1": lam1, "lambda2": lam2,
         "x1": x1[e1], "x2": x2[e2], "joint1": both[e1], "joint2": both[e2],
         "n00": int(np.sum(~e1 & ~e2)), "n": n, "exceed_idx": np.flatnonzero(e1 | e2),
         "exceed_rows": [(float(a), float(b), bool(c), bool(e))
                         for a, b, c, e in zip(x1, x2, e1, e2) if c or e]}
    nll = _bv_nll_legacy if legacy else _bv_nll
    if global_fit:
        def fn(th):
            return nll(th[0], th[1:], d)
        start = np.concatenate([[0.8], mpar])
    else:
        def fn(th):
            return nll(th[0], mpar, d)
        start = np.array([0.8])

    if method is None and legacy:
        method = "BFGS"
    ctrl = dict(control or {})
    if method == "BFGS":
        res = vmmin(fn, start, **ctrl)
    elif method == "Nelder-Mead":
        if not global_fit:
            warnings.warn("one-dimensional optimization by Nelder-Mead is unreliable",
                          RuntimeWarning, stacklevel=2)
        res = nmmin(fn, start, **ctrl)
    elif not global_fit:
        res = _brent_alpha(fn)
    else:
        res, _ = minimize_nll(fn, start, legacy=False, control=ctrl, hessian=False)
    if res.convergence:
        warnings.warn("optimization may not have succeeded", RuntimeWarning, stacklevel=2)
    par = res.par
    ndeps = 1e-3 if (legacy or method is not None) else 1e-4 * np.maximum(np.abs(par), 1e-6)
    if not legacy:
        # the relative step must keep α inside (0, 1)
        ndeps = np.minimum(ndeps, 0.5 * min(par[0], 1 - par[0]) * np.ones_like(par))
    try:
        hess = optimhess(fn, par, ndeps=ndeps)
        varcov = invert_hessian(hess)
    except FloatingPointError as e:
        warnings.warn(f"Hessian could not be computed: {e}", RuntimeWarning, stacklevel=2)
        varcov = np.full((par.size, par.size), np.nan)
    ses = ses_from(varcov)
    names = ["xi", "beta"]
    if global_fit:
        pe1, ps1 = pd.Series(par[1:3], index=names), pd.Series(ses[1:3], index=names)
        pe2, ps2 = pd.Series(par[3:5], index=names), pd.Series(ses[3:5], index=names)
    else:
        pe1, ps1, pe2, ps2 = out1.par_ests, out1.par_ses, out2.par_ests, out2.par_ses
    return GPDBivFit(
        n=n, data1=x1[e1], delta1=both[e1], data2=x2[e2], delta2=both[e2],
        u1=uu[0], ne1=out1.n_exceed, lambda1=lam1, u2=uu[1], ne2=out2.n_exceed,
        lambda2=lam2, alpha=float(par[0]), alpha_se=float(ses[0]),
        par_ests1=pe1, par_ses1=ps1, par_ests2=pe2, par_ses2=ps2,
        convergence=res.convergence, nllh_final=res.value, global_fit=global_fit,
        varcov=varcov, margins=(out1, out2), legacy=legacy)


def _brent_alpha(fn):
    r = optimize.minimize_scalar(lambda a: fn(np.array([a])), bounds=(0.0, 1.0),
                                 method="bounded", options={"xatol": 1e-12, "maxiter": 1000})
    return OptimResult(np.array([float(r.x)]), float(r.fun), int(r.nfev),
                       0 if r.success else 1)


# ------------------------------------------------------------------ interpret
def _tail_prob(x, u, lam, xi, sigma):
    if xi == 0:
        return lam * math.exp(-(x - u) / sigma)
    t = 1 + xi * (x - u) / sigma
    if t <= 0:
        return 0.0  # beyond the upper end point (ξ < 0)
    return lam * math.exp(-math.log(t) / xi)


def interpret_gpdbiv(fit: GPDBivFit, x: float, y: float, *, legacy: bool | None = None
                     ) -> pd.Series:
    """Exceedance probabilities at the point ``(x, y)`` above both thresholds
    (evir ``interpret.gpdbiv``).

    Returns a Series: ``p1`` = P(X > x), ``p2`` = P(Y > y), ``p12`` =
    P(X > x and Y > y), ``p1p2`` = ``p1 * p2`` (the joint probability under
    independence), ``p2_given_1`` = P(Y > y | X > x) and ``p1_given_2`` =
    P(X > x | Y > y). evir prints these and returns them unnamed.

    ``legacy`` defaults to the fit's mode; ``legacy=True`` uses evir's
    formulas, which compute ``p12`` as ``1 − F1 − F2 + F12`` (losing digits
    to cancellation) and fail at ξ = 0.
    """
    legacy = fit.legacy if legacy is None else legacy
    if fit.u1 > x:
        raise ValueError("Point below x threshold")
    if fit.u2 > y:
        raise ValueError("Point below y threshold")
    xi1, s1 = float(fit.par_ests1.iloc[0]), float(fit.par_ests1.iloc[1])
    xi2, s2 = float(fit.par_ests2.iloc[0]), float(fit.par_ests2.iloc[1])
    a = fit.alpha
    if legacy:
        p = _rpow

        def marg(v, u, lam, xi, sig):
            return 1 - lam * p(1 + (xi * (v - u)) / sig, -1 / xi)

        def Z(v, u, lam, xi, sig):
            return p(lam, -1) * p(1 + (xi * max(v - u, 0.0)) / sig, 1 / xi)

        V = p(p(Z(x, fit.u1, fit.lambda1, xi1, s1), -1 / a)
              + p(Z(y, fit.u2, fit.lambda2, xi2, s2), -1 / a), a)
        p1 = 1 - marg(x, fit.u1, fit.lambda1, xi1, s1)
        p2 = 1 - marg(y, fit.u2, fit.lambda2, xi2, s2)
        p12 = 1 - marg(x, fit.u1, fit.lambda1, xi1, s1) - marg(y, fit.u2, fit.lambda2, xi2, s2) \
            + (1 - V)
    else:
        p1 = _tail_prob(x, fit.u1, fit.lambda1, xi1, s1)
        p2 = _tail_prob(y, fit.u2, fit.lambda2, xi2, s2)
        # z = 1/p on the Fréchet scale, so V(z1, z2) = (p1^(1/α) + p2^(1/α))^α
        # and P(X > x, Y > y) = p1 + p2 − V
        v = (p1 ** (1 / a) + p2 ** (1 / a)) ** a if p1 > 0 and p2 > 0 else max(p1, p2)
        p12 = max(p1 + p2 - v, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        vals = [p1, p2, p12, p1 * p2,
                p12 / p1 if p1 else math.nan, p12 / p2 if p2 else math.nan]
    return pd.Series(vals, index=["p1", "p2", "p12", "p1p2", "p2_given_1", "p1_given_2"])
