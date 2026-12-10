"""R's optimisers, ported line by line from ``src/appl/optim.c``: Nelder–Mead
(``nmmin``, behind every evir fit) and BFGS (``vmmin``). With R's default
control they follow R's path, so ``legacy=True`` fits reproduce evir's (not
fully converged) estimates; by default the same algorithm runs to a much
tighter tolerance, with restarts."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ._rcompat import fmingr, optimhess
from ._validate import warn

R_RELTOL = math.sqrt(np.finfo(float).eps)  # 1.490116e-08, R's default reltol
_BIG = 1.0e35


@dataclass
class OptimResult:
    par: np.ndarray
    value: float
    fncount: int
    convergence: int  # 0 = ok, 1 = maxit reached, 10 = degenerate simplex (R codes)


class ConvergenceMixin:
    """``convergence`` is R's ``optim`` code (0 = success, as evir's
    ``$converged``); ``converged`` reads it as a bool, None if no optimiser ran."""

    convergence: int | None

    @property
    def converged(self) -> bool | None:
        return None if self.convergence is None else self.convergence == 0


def summary_table(ests: pd.Series, ses: pd.Series) -> list[str]:
    """The parameter table of the fits' ``summary()``: each estimate with its
    standard error (NaN where ``ses`` has none)."""
    return [f"{'':8s}{'estimate':>14s}{'std.err':>14s}",
            *(f"{k:8s}{e:14.6g}{s:14.6g}"
              for k, e, s in zip(ests.index, ests, ses.reindex(ests.index)))]


@np.errstate(all="ignore")  # objectives probe infeasible points, where R's arithmetic is silent
def nmmin(fn: Callable[[np.ndarray], float], par, *, abstol: float = -math.inf,
          reltol: float = R_RELTOL, alpha: float = 1.0, beta: float = 0.5,
          gamma: float = 2.0, maxit: int = 500, big: float = _BIG) -> OptimResult:
    """R's Nelder–Mead minimiser, ported literally (1-based indices kept as H, L).
    Non-finite values count as ``big``: R's 1e35, or inf, so that no
    infeasible point can beat a feasible one with a value above 1e35."""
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
        return v if math.isfinite(v) else big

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


Scale = Callable[[np.ndarray], "np.ndarray | tuple"]


def nmmin_restarted(fn: Callable[[np.ndarray], float], par, restarts: int,
                    scale: Scale | None = None, **control) -> OptimResult:
    """``nmmin`` around ``par`` in units of ``scale(par)``, each parameter's
    natural size there (default 1), so that the first simplex steps ``0.1 *
    scale(par)`` whatever the parameters' magnitudes (R's: ``0.1 * max |par|``
    in every direction). Restarted with a fresh simplex around its own solution
    (which escapes Nelder–Mead stalls) until the value stops improving, at most
    ``restarts`` times."""
    def run(centre):
        s = np.ones(centre.size) if scale is None else np.asarray(scale(centre), float)
        r = nmmin(lambda t: fn(centre + s * t), np.zeros(centre.size), **control)
        return OptimResult(centre + s * r.par, r.value, r.fncount, r.convergence)

    res = run(np.asarray(par, float))
    for _ in range(restarts):
        again = run(res.par)  # never worse: it starts at res.par
        improved = again.value < res.value - 1e-12 * (abs(res.value) + 1e-12)
        code = again.convergence if improved else min(res.convergence, again.convergence)
        res = OptimResult(again.par, again.value, res.fncount + again.fncount, code)
        if not improved:
            break
    return res


def minimize_nll(fn: Callable[[np.ndarray], float], start, *, legacy: bool,
                 control: dict | None = None, hessian: bool = True,
                 scale: Scale | None = None) -> tuple[OptimResult, np.ndarray]:
    """evir's ``optim(start, fn, hessian = TRUE)``: returns ``(OptimResult, varcov)``.

    ``legacy=True`` runs R's Nelder–Mead once with R's defaults and R's Hessian
    step. Otherwise each parameter is measured in units of ``scale(par)``, its
    natural size (1 for a shape, the scale parameter for a scale or location
    parameter), so that the fit does not depend on where the data lie or on
    their units (B20): Nelder–Mead runs to ``reltol`` 1e-13 with restarts and
    infeasible points at inf, and the Hessian step is ``1e-4 * scale`` at the
    optimum (R's absolute 1e-3 ruins the standard errors of small parameters,
    B15). ``control`` is ``optim(control = )``. ``varcov`` is NaN if not
    ``hessian``.
    """
    try:
        if legacy:
            res = nmmin(fn, start, **(control or {}))
        else:
            res = nmmin_restarted(fn, start, 5, scale, **{"reltol": 1e-13, "maxit": 20000,
                                                          "big": math.inf, **(control or {})})
    except ValueError as e:  # R's "function cannot be evaluated at initial parameters"
        raise ValueError("the likelihood cannot be evaluated at the starting values: the data "
                         "are probably degenerate (too few observations, constant values or "
                         "extreme ties)") from e
    if res.convergence:
        warn("optimization may not have succeeded", RuntimeWarning)
    if not hessian:
        return res, np.full((res.par.size,) * 2, np.nan)
    ndeps = 1e-3 if legacy else 1e-4 * (1.0 if scale is None else np.asarray(scale(res.par), float))
    return res, inverse_hessian(fn, res.par, ndeps)


def inverse_hessian(fn, par: np.ndarray, ndeps) -> np.ndarray:
    """``solve(optimHess(par, fn))``, evir's covariance matrix. NaN, with a
    warning, where R stops with an error."""
    try:
        return np.linalg.inv(optimhess(fn, par, ndeps=ndeps))
    except FloatingPointError as e:
        msg = f"Hessian could not be computed: {e}"
    except np.linalg.LinAlgError:
        msg = "Hessian is singular; standard errors unavailable"
    warn(msg, RuntimeWarning)
    return np.full((par.size, par.size), np.nan)


def ses_from(varcov) -> np.ndarray:
    d = np.diag(varcov)
    if np.any(d < 0):
        warn("negative variance estimate; NaN standard error", RuntimeWarning)
    with np.errstate(invalid="ignore"):
        return np.sqrt(d)


@np.errstate(all="ignore")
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
    steps = np.full(n, float(ndeps))
    g = fmingr(fn, b, steps)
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
                g = fmingr(fn, b, steps)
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
