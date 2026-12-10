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
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy import optimize

from ._optim import (
    ConvergenceMixin,
    OptimResult,
    inverse_hessian,
    minimize_nll,
    nmmin,
    ses_from,
    summary_table,
    vmmin,
)
from ._rcompat import r_log, r_pow, r_sum
from ._validate import check_choice, warn
from .tails import GPDFit, gpd

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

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

    def dep_func(self, x, y, alpha=None) -> np.ndarray:
        """The logistic exponent measure ``V(x, y)`` (evir ``dep.func``)."""
        with np.errstate(divide="ignore", invalid="ignore"):
            return _v(np.log(x), np.log(y), self.alpha if alpha is None else alpha)

    def summary(self) -> str:
        how = ("joint (global) fit" if self.global_fit
               else "dependence fitted with margins fixed at their GPD fits")
        ests, ses = (pd.concat([pd.Series({"alpha": a}), m1.add_suffix("1"), m2.add_suffix("2")])
                     for a, m1, m2 in ((self.alpha, self.par_ests1, self.par_ests2),
                                       (self.alpha_se, self.par_ses1, self.par_ses2)))
        lines = [f"Bivariate GPD, logistic dependence; {how}",
                 *(f"margin {i}: threshold {u:g}, {ne} exceedances (rate {lam:.6g})"
                   for i, u, ne, lam in ((1, self.u1, self.ne1, self.lambda1),
                                         (2, self.u2, self.ne2, self.lambda2))),
                 f"joint exceedances: {int(np.sum(self.delta1))} of {self.n} observations",
                 *summary_table(ests, ses),
                 (f"neg. log-likelihood {self.nllh_final:.6f}; "
                  f"convergence code {self.convergence}")]
        return "\n".join(lines)

    def plot(self, which: str = "survival", **kwargs) -> Figure | Axes:
        """Draw a diagnostic plot ("data", "joint", "survival", "tail1" or
        "tail2"); needs matplotlib. See :func:`evip.plot.plot_gpdbiv`."""
        from .plot import plot_gpdbiv
        return plot_gpdbiv(self, which, **kwargs)

    __str__ = summary


# ------------------------------------------------------------------ likelihoods
def _v(lx, ly, alpha):
    """``V(x, y) = (x^(−1/α) + y^(−1/α))^α`` from ``log x`` and ``log y``, on the
    log scale: the powers underflow for small α (strong dependence; B21)."""
    return np.exp(alpha * np.logaddexp(-lx / alpha, -ly / alpha))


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
    v0 = float(_v(lc1, lc2, a))
    if v0 >= 1:
        return math.inf
    t4 = d["n00"] * math.log1p(-v0)
    return -(math.fsum(t1) + math.fsum(t2) + math.fsum(t3) + t4)


def _bv_nll_legacy(alpha, m, d):
    """evir's ``negloglik`` in R's scalar arithmetic: each observation's four
    terms, three of them multiplied by 0 (NaN if not finite), summed in data
    order. All censored observations have the same terms."""
    xi1, s1, xi2, s2 = (float(v) for v in m)
    alpha = float(alpha)
    if alpha <= 0 or alpha >= 1 or s1 <= 0 or s2 <= 0:
        return 1e6
    l1, l2, u1, u2 = d["lambda1"], d["lambda2"], d["u1"], d["u2"]
    p = r_pow
    c1, c2 = p(l1, -1), p(l2, -1)

    def Z(y, u, lam, xi, sig):
        return p(lam, -1) * p(1 + (xi * max(y - u, 0.0)) / sig, 1 / xi)

    def K(z, lam, xi, sig):  # evir's Kfunc, given Zfunc's value z
        return -p(lam, -xi) * p(sig, -1) * p(z, 1 - xi)

    def S(x, y):
        return p(x, -1 / alpha) + p(y, -1 / alpha)

    def V1(x, y):
        return -p(x, -(1 / alpha) - 1) * p(S(x, y), alpha - 1)

    def V2(x, y):
        return -(alpha - 1) * p(alpha, -1) * p(x * y, -(1 / alpha) - 1) * p(S(x, y), alpha - 2)

    t4 = r_log(1 - p(S(c1, c2), alpha))

    def allterm(x, y, e1, e2):
        z1, z2 = Z(x, u1, l1, xi1, s1), Z(y, u2, l2, xi2, s2)
        k1, k2 = K(z1, l1, xi1, s1), K(z2, l2, xi2, s2)
        return (e1 * e2 * r_log(k1 * k2 * V2(z1, z2)) + e2 * (1 - e1) * r_log(k2 * V1(z2, c1))
                + e1 * (1 - e2) * r_log(k1 * V1(z1, c2)) + (1 - e1) * (1 - e2) * t4)

    try:
        arr = np.full(d["n"], allterm(u1, u2, 0, 0))
        arr[d["exceed_idx"]] = [allterm(*row) for row in d["exceed_rows"]]
    except ZeroDivisionError:  # xi = 0
        return math.nan
    return -r_sum(arr)


# --------------------------------------------------------------------- fitting
def _pair(data1, data2, legacy):
    if (not legacy and isinstance(data1, pd.Series) and isinstance(data2, pd.Series)
            and not data1.index.equals(data2.index)):
        if not (data1.index.is_unique and data2.index.is_unique):
            raise ValueError("data1 and data2 have different, non-unique indexes; "
                             "cannot pair them")
        joined = pd.concat([data1, data2], axis=1, join="inner")
        if len(joined) < max(len(data1), len(data2)):
            warn(f"data1 and data2 paired on their common index: {len(joined)} "
                 f"of {len(data1)} and {len(data2)} observations")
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

    Each margin (threshold ``u1``/``u2`` or ``ne1``/``ne2`` upper order
    statistics) is fitted with :func:`gpd`. With ``global_fit=False`` only the
    dependence ``α`` is then estimated, the margins fixed (so ``alpha_se``
    ignores their uncertainty); with ``global_fit=True`` all five parameters
    jointly. Observations are paired by position, two Series with different
    indexes on their common index (evir: by position); pairs with a NaN are
    dropped.

    ``method="BFGS"`` or ``"Nelder-Mead"`` runs R's optimiser of that name with
    R's settings and ``control`` (R's ``optim(control = )``). The default is
    evir's BFGS with ``legacy=True``; otherwise a tightly converged optimiser
    (bounded Brent for ``α`` alone, restarted Nelder–Mead, which takes
    ``control`` too, for the joint fit) and a Hessian with steps in each
    parameter's natural unit (B11, B15, B20).
    """
    if (ne1 is None) == (u1 is None):
        raise ValueError("Enter EITHER a threshold or the number of upper extremes "
                         "for margin 1")
    if (ne2 is None) == (u2 is None):
        raise ValueError("Enter EITHER a threshold or the number of upper extremes "
                         "for margin 2")
    check_choice(method, (None, "BFGS", "Nelder-Mead"), "method")
    if method is None and legacy:
        method = "BFGS"
    if control and method is None and not global_fit:
        raise ValueError("control is for R's optimisers and the joint fit; the default "
                         "search for alpha alone (Brent's method) takes none")
    x1, x2 = _pair(data1, data2, legacy)
    n = x1.size
    out1 = gpd(x1, threshold=u1, nextremes=ne1, legacy=legacy)
    out2 = gpd(x2, threshold=u2, nextremes=ne2, legacy=legacy)
    uu = (out1.threshold, out2.threshold)
    e1, e2 = x1 > uu[0], x2 > uu[1]
    lam1, lam2 = e1.sum() / n, e2.sum() / n
    mpar = np.concatenate([out1.par_ests.to_numpy(), out2.par_ests.to_numpy()])
    both = e1 & e2
    d = {"u1": uu[0], "u2": uu[1], "lambda1": lam1, "lambda2": lam2}
    if legacy:  # evir's likelihood runs over the observations in data order
        d.update(n=n, exceed_idx=np.flatnonzero(e1 | e2),
                 exceed_rows=[(float(a), float(b), int(c), int(e))
                              for a, b, c, e in zip(x1, x2, e1, e2) if c or e])
    else:
        d.update(x1=x1[e1], x2=x2[e2], joint1=both[e1], joint2=both[e2],
                 n00=int(np.sum(~e1 & ~e2)))
    nll = _bv_nll_legacy if legacy else _bv_nll
    if global_fit:
        def fn(th):
            return nll(th[0], th[1:], d)
        start = np.concatenate([[0.8], mpar])
    else:
        def fn(th):
            return nll(th[0], mpar, d)
        start = np.array([0.8])

    def scale(th):  # natural units of alpha (xi1, beta1, xi2, beta2)
        return np.array([1, 1, th[2], 1, th[4]]) if th.size > 1 else np.ones(1)

    if method == "Nelder-Mead" and not global_fit:
        warn("one-dimensional optimization by Nelder-Mead is unreliable", RuntimeWarning)
    if method is None and global_fit:  # warns itself if it does not converge
        res, _ = minimize_nll(fn, start, legacy=False, control=control, hessian=False, scale=scale)
    else:
        if method is None:
            res = _brent_alpha(fn)
        elif method == "BFGS":
            res = vmmin(fn, start, **(control or {}))
        else:
            res = nmmin(fn, start, **(control or {}))
        if res.convergence:
            warn("optimization may not have succeeded", RuntimeWarning)
    par = res.par
    ndeps = 1e-3 if (legacy or method is not None) else 1e-4 * scale(par)
    if not legacy:  # the step must keep α inside (0, 1)
        ndeps = np.minimum(ndeps, 0.5 * min(par[0], 1 - par[0]))
    varcov = inverse_hessian(fn, par, ndeps)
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
    """``P(X > x) = λ (1 + ξ (x − u)/σ)^(−1/ξ)`` above ``u``; 0 beyond the upper
    end point (ξ < 0)."""
    e = (np.asarray(x, dtype=float) - u) / sigma
    if xi == 0:
        return lam * np.exp(-e)
    t = 1 + xi * e
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(t > 0, lam * np.exp(-np.log(t) / xi), 0.0)


def _joint(p1, p2, alpha):
    """``V(1/p1, 1/p2)`` (``F(x, y) = 1 − V``) and ``P(X > x, Y > y) = p1 + p2 −
    V``, kept within ``[0, min(p1, p2)]`` against rounding, from the marginal
    exceedance probabilities."""
    with np.errstate(divide="ignore"):
        v = _v(-np.log(p1), -np.log(p2), alpha)
    return v, np.clip(p1 + p2 - v, 0.0, np.minimum(p1, p2))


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
    to cancellation, all of them for small α: B21) and break down at ξ = 0.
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
        p = r_pow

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
        p12 = _joint(p1, p2, a)[1]
    p1, p2, p12 = np.float64(p1), np.float64(p2), np.float64(p12)
    with np.errstate(divide="ignore", invalid="ignore"):  # R's x / 0
        vals = [p1, p2, p12, p1 * p2, p12 / p1, p12 / p2]
    return pd.Series(vals, index=["p1", "p2", "p12", "p1p2", "p2_given_1", "p1_given_2"])
