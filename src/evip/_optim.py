"""Optimisation used by the fitting functions.

``nmmin`` is a line-by-line port of R's Nelder–Mead (``nmmin`` in
``src/appl/optim.c``), the method ``optim()`` uses by default and therefore
the one behind every evir fit. With R's default control it follows the same
path as R, so ``legacy=True`` fits reproduce evir's (not fully converged)
estimates. The default evip mode runs the same algorithm to a much tighter
tolerance, with restarts, so the estimate is the actual maximum-likelihood
point.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ._rcompat import optimhess

__all__ = ["nmmin", "vmmin", "OptimResult", "ConvergenceMixin", "minimize_nll", "R_RELTOL"]

R_RELTOL = math.sqrt(np.finfo(float).eps)  # 1.490116e-08, R's default reltol
_BIG = 1.0e35


@dataclass
class OptimResult:
    par: np.ndarray
    value: float
    fncount: int
    convergence: int  # 0 = ok, 1 = maxit reached, 10 = degenerate simplex (R codes)


class ConvergenceMixin:
    """For fit results that keep R's ``optim`` convergence code in ``convergence``.

    The code follows R (and evir's ``$converged``): **0 means success**. The
    ``converged`` property is the boolean reading of it, so that
    ``if fit.converged:`` does what it says.
    """

    convergence: int | None

    @property
    def converged(self) -> bool | None:
        """``True`` if the optimiser reported success (code 0); ``None`` if no
        optimiser ran (probability-weighted-moment fits)."""
        return None if self.convergence is None else self.convergence == 0


def nmmin(fn: Callable[[np.ndarray], float], par, *, abstol: float = -math.inf,
          reltol: float = R_RELTOL, alpha: float = 1.0, beta: float = 0.5,
          gamma: float = 2.0, maxit: int = 500) -> OptimResult:
    """R's Nelder–Mead minimiser, ported literally (1-based indices kept as H, L)."""
    bvec = np.array(par, dtype=float)
    n = bvec.size
    if maxit <= 0:
        return OptimResult(bvec, float(fn(bvec)), 0, 0)
    f = float(fn(bvec))
    if not math.isfinite(f):
        raise ValueError("function cannot be evaluated at initial parameters")
    funcount = 1
    convtol = reltol * (abs(f) + reltol)
    n1 = n + 1
    C = n + 2
    P = np.zeros((n + 1, n + 2))  # rows 0..n-1 parameters, row n values
    P[n1 - 1, 0] = f
    P[:n, 0] = bvec
    L = 1
    size = 0.0
    step = 0.0
    for i in range(n):
        if 0.1 * abs(bvec[i]) > step:
            step = 0.1 * abs(bvec[i])
    if step == 0.0:
        step = 0.1
    for j in range(2, n1 + 1):
        P[:n, j - 1] = bvec
        trystep = step
        while P[j - 2, j - 1] == bvec[j - 2]:
            P[j - 2, j - 1] = bvec[j - 2] + trystep
            trystep *= 10
        size += trystep
    oldsize = size
    calcvert = True
    fail = 0

    def ev(x):
        v = float(fn(x))
        return v if math.isfinite(v) else _BIG

    while True:
        if calcvert:
            for j in range(n1):
                if j + 1 != L:
                    bvec = P[:n, j].copy()
                    P[n1 - 1, j] = ev(bvec)
                    funcount += 1
            calcvert = False

        VL = P[n1 - 1, L - 1]
        VH = VL
        H = L
        for j in range(1, n1 + 1):
            if j != L:
                f = P[n1 - 1, j - 1]
                if f < VL:
                    L = j
                    VL = f
                if f > VH:
                    H = j
                    VH = f

        if VH <= VL + convtol or VL <= abstol:
            break

        for i in range(n):
            temp = -P[i, H - 1]
            for j in range(n1):
                temp += P[i, j]
            P[i, C - 1] = temp / n
        bvec = (1.0 + alpha) * P[:n, C - 1] - alpha * P[:n, H - 1]
        f = ev(bvec)
        funcount += 1
        VR = f
        if VR < VL:
            P[n1 - 1, C - 1] = f
            for i in range(n):
                f = gamma * bvec[i] + (1 - gamma) * P[i, C - 1]
                P[i, C - 1] = bvec[i]
                bvec[i] = f
            f = ev(bvec)
            funcount += 1
            if f < VR:
                P[:n, H - 1] = bvec
                P[n1 - 1, H - 1] = f
            else:
                P[:n, H - 1] = P[:n, C - 1]
                P[n1 - 1, H - 1] = VR
        else:
            if VR < VH:
                P[:n, H - 1] = bvec
                P[n1 - 1, H - 1] = VR
            bvec = (1 - beta) * P[:n, H - 1] + beta * P[:n, C - 1]
            f = ev(bvec)
            funcount += 1
            if f < P[n1 - 1, H - 1]:
                P[:n, H - 1] = bvec
                P[n1 - 1, H - 1] = f
            elif VR >= VH:
                calcvert = True
                size = 0.0
                for j in range(n1):
                    if j + 1 != L:
                        for i in range(n):
                            P[i, j] = beta * (P[i, j] - P[i, L - 1]) + P[i, L - 1]
                            size += abs(P[i, j] - P[i, L - 1])
                if size < oldsize:
                    oldsize = size
                else:
                    fail = 10
                    break
        if funcount > maxit:
            break

    if funcount > maxit:
        fail = 1
    return OptimResult(P[:n, L - 1].copy(), float(P[n1 - 1, L - 1]), funcount, fail)


def minimize_nll(fn: Callable[[np.ndarray], float], start, *, legacy: bool,
                 control: dict | None = None, hessian: bool = True):
    """Minimise a negative log-likelihood the evir way.

    * ``legacy=True``: one ``nmmin`` run with R's defaults (``reltol`` 1.49e-8,
      ``maxit`` 500), as ``optim(start, fn, hessian = TRUE)`` does.
    * default: ``nmmin`` with ``reltol`` 1e-13 and ``maxit`` 20000, restarted
      from its own solution until the value stops improving.

    ``control`` overrides ``reltol``/``abstol``/``maxit``/``alpha``/``beta``/
    ``gamma``, like ``optim(control = )``. Returns ``(OptimResult, hessian)``.
    The Hessian is R's ``optimHess`` at the solution, or None if it cannot be
    computed (a warning is issued).
    """
    ctrl = {} if legacy else {"reltol": 1e-13, "maxit": 20000}
    ctrl.update(control or {})
    try:
        res = nmmin(fn, start, **ctrl)
    except ValueError as e:  # R's "function cannot be evaluated at initial parameters"
        raise ValueError("the likelihood cannot be evaluated at the starting values: the data "
                         "are probably degenerate (too few observations, constant values or "
                         "extreme ties)") from e
    if not legacy:
        for _ in range(5):  # restarts: a fresh simplex escapes NM stagnation
            again = nmmin(fn, res.par, **ctrl)
            improved = again.value < res.value - 1e-12 * (abs(res.value) + 1e-12)
            if again.value <= res.value:
                res = OptimResult(again.par, again.value, res.fncount + again.fncount,
                                  again.convergence)
            if not improved:
                break
    if res.convergence:
        warnings.warn("optimization may not have succeeded", RuntimeWarning, stacklevel=3)
    hess = None
    if hessian:
        # R's optimHess uses an absolute step of 1e-3, which is far too large
        # for small parameters (e.g. scales of daily returns, ~1e-3) and gives
        # badly wrong standard errors (B15). Default: a step relative to each
        # parameter.
        ndeps = 1e-3 if legacy else 1e-4 * np.maximum(np.abs(res.par), 1e-6)
        try:
            hess = optimhess(fn, res.par, ndeps=ndeps)
        except FloatingPointError as e:
            warnings.warn(f"Hessian could not be computed: {e}", RuntimeWarning, stacklevel=3)
    return res, hess


def invert_hessian(hess) -> np.ndarray:
    """``solve(hessian)`` with NaNs when singular (R would stop with an error)."""
    if hess is None:
        return None
    try:
        return np.linalg.inv(hess)
    except np.linalg.LinAlgError:
        warnings.warn("Hessian is singular; standard errors unavailable", RuntimeWarning,
                      stacklevel=3)
        return np.full_like(hess, np.nan)


def ses_from(varcov) -> np.ndarray:
    d = np.diag(varcov)
    with np.errstate(invalid="ignore"):
        if np.any(d < 0):
            warnings.warn("negative variance estimate; NaN standard error", RuntimeWarning,
                          stacklevel=3)
        return np.sqrt(d)


def _fmingr(fn, p, ndeps=1e-3):
    # R's numerical gradient for optim() (central differences, absolute step)
    df = np.empty_like(p)
    x = p.copy()
    for i in range(p.size):
        x[i] = p[i] + ndeps
        v1 = float(fn(x))
        x[i] = p[i] - ndeps
        v2 = float(fn(x))
        df[i] = (v1 - v2) / (2 * ndeps)
        if not math.isfinite(df[i]):
            raise FloatingPointError(f"non-finite finite-difference value [{i + 1}]")
        x[i] = p[i]
    return df


def vmmin(fn: Callable[[np.ndarray], float], par, *, abstol: float = -math.inf,
          reltol: float = R_RELTOL, maxit: int = 100, ndeps: float = 1e-3) -> OptimResult:
    """R's BFGS (``vmmin`` in ``src/appl/optim.c``) with R's numerical
    gradient, as ``optim(par, fn, method = "BFGS")`` runs it. Ported literally."""
    stepredn, acctol, reltest = 0.2, 0.0001, 10.0
    b = np.array(par, dtype=float)
    n = b.size
    if maxit <= 0:
        return OptimResult(b, float(fn(b)), 0, 0)
    f = float(fn(b))
    if not math.isfinite(f):
        raise ValueError("initial value in 'vmmin' is not finite")
    fmin = f
    funcount = gradcount = 1
    g = _fmingr(fn, b, ndeps)
    it = 1
    ilast = gradcount
    B = np.zeros((n, n))
    t = np.zeros(n)
    X = np.zeros(n)
    c = np.zeros(n)
    count = 0
    while True:
        if ilast == gradcount:
            B[:] = 0.0
            np.fill_diagonal(B, 1.0)
        X[:] = b
        c[:] = g
        gradproj = 0.0
        for i in range(n):
            s = 0.0
            for j in range(i + 1):
                s -= B[i, j] * g[j]
            for j in range(i + 1, n):
                s -= B[j, i] * g[j]
            t[i] = s
            gradproj += s * g[i]
        if gradproj < 0.0:
            steplength = 1.0
            accpoint = False
            while True:
                count = 0
                for i in range(n):
                    b[i] = X[i] + steplength * t[i]
                    if reltest + X[i] == reltest + b[i]:
                        count += 1
                if count < n:
                    f = float(fn(b))
                    funcount += 1
                    accpoint = math.isfinite(f) and f <= fmin + gradproj * steplength * acctol
                    if not accpoint:
                        steplength *= stepredn
                if count == n or accpoint:
                    break
            enough = (f > abstol) and abs(f - fmin) > reltol * (abs(fmin) + reltol)
            if not enough:
                count = n
                fmin = f
            if count < n:
                fmin = f
                g = _fmingr(fn, b, ndeps)
                gradcount += 1
                it += 1
                D1 = 0.0
                for i in range(n):
                    t[i] = steplength * t[i]
                    c[i] = g[i] - c[i]
                    D1 += t[i] * c[i]
                if D1 > 0:
                    D2 = 0.0
                    for i in range(n):
                        s = 0.0
                        for j in range(i + 1):
                            s += B[i, j] * c[j]
                        for j in range(i + 1, n):
                            s += B[j, i] * c[j]
                        X[i] = s
                        D2 += s * c[i]
                    D2 = 1.0 + D2 / D1
                    for i in range(n):
                        for j in range(i + 1):
                            B[i, j] += (D2 * t[i] * t[j] - X[i] * t[j] - t[i] * X[j]) / D1
                else:
                    ilast = gradcount
            else:
                if ilast < gradcount:
                    count = 0
                    ilast = gradcount
        else:
            count = 0
            if ilast == gradcount:
                count = n
            else:
                ilast = gradcount
        if it >= maxit:
            break
        if gradcount - ilast > 2 * n:
            ilast = gradcount
        if count == n and ilast == gradcount:
            break
    return OptimResult(b.copy(), fmin, funcount, 0 if it < maxit else 1)
