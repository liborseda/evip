"""Small, exact re-implementations of R functions whose behaviour evir's
results depend on.

These are internal: evir's numbers are only reproducible if helpers such as
``ppoints``, ``seq(length=)``, ``optimHess`` and ``spline(method="fmm")``
behave like R's, down to the formulas used.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

__all__ = ["ppoints", "seq_length", "r_mean", "r_var", "optimhess", "fmm_spline_coef",
           "fmm_spline_eval", "spline"]


def ppoints(n: int | np.ndarray) -> np.ndarray:
    """R's ``ppoints``: plotting positions ``(i - a) / (n + 1 - 2a)``.

    ``a = 3/8`` for ``n <= 10`` and ``1/2`` otherwise. If ``n`` is an array
    (length > 1) its length is used, as in R.
    """
    arr = np.asarray(n)
    if arr.ndim > 0 and arr.size > 1:
        n = arr.size
    else:
        n = int(arr.reshape(-1)[0]) if arr.ndim else int(arr)
    if n <= 0:
        return np.empty(0)
    a = 3.0 / 8.0 if n <= 10 else 0.5
    return (np.arange(1, n + 1) - a) / (n + 1 - 2 * a)


def seq_length(start: float, stop: float, n: int) -> np.ndarray:
    """R's ``seq(from, to, length.out = n)``, with R's exact arithmetic.

    R computes ``c(from, from + (1:(n-2)) * ((to - from)/(n-1)), to)``; the
    end points are exact. This matters where evir truncates the result
    (``trunc(seq(...))`` in ``shape``, ``quant`` and ``hill``).
    """
    n = int(n)
    if n < 0:
        raise ValueError("n must be non-negative")
    if n == 0:
        return np.empty(0)
    if n == 1:
        return np.array([float(start)])
    if n == 2:
        return np.array([float(start), float(stop)])
    if start == stop:
        return np.full(n, float(start))
    by = (stop - start) / (n - 1)
    out = np.empty(n)
    out[0] = start
    out[1:-1] = start + np.arange(1, n - 1) * by
    out[-1] = stop
    return out


def r_mean(x) -> float:
    """R's ``mean``: sum accumulated in extended precision, then a correction
    pass. ``math.fsum`` (exactly rounded) reproduces it in practice."""
    x = np.asarray(x, dtype=float).ravel()
    m = math.fsum(x) / x.size
    return m + math.fsum(x - m) / x.size


def r_var(x) -> float:
    """R's ``var`` for a vector: the sample variance (denominator n - 1),
    two-pass and accurately summed like R's ``cov.c``."""
    x = np.asarray(x, dtype=float).ravel()
    m = r_mean(x)
    return math.fsum((x - m) ** 2) / (x.size - 1)


def _num_grad(fn: Callable, p: np.ndarray, ndeps: np.ndarray) -> np.ndarray:
    # R optim.c ``fmingr`` without bounds and with parscale = fnscale = 1.
    df = np.empty_like(p)
    x = p.copy()
    for i in range(p.size):
        eps = ndeps[i]
        x[i] = p[i] + eps
        val1 = fn(x)
        x[i] = p[i] - eps
        val2 = fn(x)
        df[i] = (val1 - val2) / (2 * eps)
        if not np.isfinite(df[i]):
            raise FloatingPointError(f"non-finite finite-difference value [{i + 1}]")
        x[i] = p[i]
    return df


def optimhess(fn: Callable[[np.ndarray], float], par, ndeps: float | np.ndarray = 1e-3) -> np.ndarray:
    """R's ``optimHess`` (also what ``optim(..., hessian = TRUE)`` returns).

    The Hessian is the central difference, with *absolute* step ``ndeps``,
    of a numerical gradient that itself uses central differences with the same
    step; the result is symmetrised. evir's standard errors are
    ``sqrt(diag(solve(H)))`` with this H, so they depend on the step.
    """
    p = np.asarray(par, dtype=float).copy()
    k = p.size
    nd = np.broadcast_to(np.asarray(ndeps, dtype=float), (k,)).copy()
    hess = np.empty((k, k))
    dpar = p.copy()
    for i in range(k):
        eps = nd[i]
        dpar[i] = p[i] + eps
        df1 = _num_grad(fn, dpar, nd)
        dpar[i] = p[i] - eps
        df2 = _num_grad(fn, dpar, nd)
        hess[i, :] = (df1 - df2) / (2 * eps)
        dpar[i] = p[i]
    return 0.5 * (hess + hess.T)


def fmm_spline_coef(x: np.ndarray, y: np.ndarray):
    """Coefficients of the Forsythe, Malcolm & Moler cubic spline.

    Port of ``fmm_spline`` in R's ``src/library/stats/src/splines.c``: the end
    conditions match the third derivatives of cubics through the first and
    last four points. Returns ``(b, c, d)`` such that on ``[x[i], x[i+1]]``
    ``s(u) = y[i] + b[i] t + c[i] t^2 + d[i] t^3`` with ``t = u - x[i]``.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = x.size
    if n < 2:
        raise ValueError("need at least two points")
    b = np.zeros(n)
    c = np.zeros(n)
    d = np.zeros(n)
    if n < 3:
        t = (y[1] - y[0]) / (x[1] - x[0])
        b[:] = t
        return b, c, d
    # 0-based translation of the 1-based C code.
    d[0] = x[1] - x[0]
    c[1] = (y[1] - y[0]) / d[0]
    for i in range(1, n - 1):
        d[i] = x[i + 1] - x[i]
        b[i] = 2.0 * (d[i - 1] + d[i])
        c[i + 1] = (y[i + 1] - y[i]) / d[i]
        c[i] = c[i + 1] - c[i]
    b[0] = -d[0]
    b[n - 1] = -d[n - 2]
    c[0] = c[n - 1] = 0.0
    if n > 3:
        c[0] = c[2] / (x[3] - x[1]) - c[1] / (x[2] - x[0])
        c[n - 1] = c[n - 2] / (x[n - 1] - x[n - 3]) - c[n - 3] / (x[n - 2] - x[n - 4])
        c[0] = c[0] * d[0] * d[0] / (x[3] - x[0])
        c[n - 1] = -c[n - 1] * d[n - 2] * d[n - 2] / (x[n - 1] - x[n - 4])
    for i in range(1, n):
        t = d[i - 1] / b[i - 1]
        b[i] = b[i] - t * d[i - 1]
        c[i] = c[i] - t * c[i - 1]
    c[n - 1] = c[n - 1] / b[n - 1]
    for i in range(n - 2, -1, -1):
        c[i] = (c[i] - d[i] * c[i + 1]) / b[i]
    b[n - 1] = (y[n - 1] - y[n - 2]) / d[n - 2] + d[n - 2] * (c[n - 2] + 2.0 * c[n - 1])
    for i in range(n - 1):
        b[i] = (y[i + 1] - y[i]) / d[i] - d[i] * (c[i + 1] + 2.0 * c[i])
        d[i] = (c[i + 1] - c[i]) / d[i]
        c[i] = 3.0 * c[i]
    c[n - 1] = 3.0 * c[n - 1]
    d[n - 1] = d[n - 2]
    return b, c, d


def fmm_spline_eval(u, x, y, b, c, d) -> np.ndarray:
    """Evaluate a spline from :func:`fmm_spline_coef` (R ``spline_eval``).

    Outside ``[x[0], x[-1]]`` the end cubics are extrapolated, as in R.
    """
    u = np.asarray(u, dtype=float)
    i = np.clip(np.searchsorted(x, u, side="right") - 1, 0, x.size - 1)
    dx = u - x[i]
    return y[i] + dx * (b[i] + dx * (c[i] + dx * d[i]))


def _regularize_mean(x, y):
    # R ``regularize.values(x, y, ties = mean)``: sort by x, average ties.
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    ux, inv = np.unique(x, return_inverse=True)
    if ux.size == x.size:
        order = np.argsort(x, kind="stable")
        return x[order], y[order]
    sums = np.bincount(inv, weights=y)
    counts = np.bincount(inv)
    return ux, sums / counts


def spline(x, y, n: int | None = None, xmin: float | None = None,
           xmax: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """R's ``spline(x, y, n, method = "fmm")`` for ``xout`` on a regular grid.

    Returns ``(xout, yout)`` where ``xout = seq(xmin, xmax, length.out = n)``
    (default ``n = 3 * length(x)``, computed before ties are collapsed, as in R).
    """
    if n is None:
        n = 3 * np.asarray(x).size
    xs, ys = _regularize_mean(x, y)
    if xs.size < 1:
        raise ValueError("zero non-NA points")
    xmin = xs[0] if xmin is None else xmin
    xmax = xs[-1] if xmax is None else xmax
    xout = seq_length(xmin, xmax, n)
    if xs.size == 1:
        return xout, np.full(xout.size, ys[0])
    b, c, d = fmm_spline_coef(xs, ys)
    return xout, fmm_spline_eval(xout, xs, ys, b, c, d)
