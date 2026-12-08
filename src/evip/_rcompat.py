"""Exact ports of the R functions that evir's numbers depend on, down to the
formulas R uses."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np


def ppoints(n: int) -> np.ndarray:
    """R's ``ppoints(n)``: ``(i - a) / (n + 1 - 2a)``, ``a = 3/8`` if ``n <= 10``, else 1/2."""
    a = 3 / 8 if n <= 10 else 0.5
    return (np.arange(1, n + 1) - a) / (n + 1 - 2 * a)


def seq_length(start: float, stop: float, n: int) -> np.ndarray:
    """R's ``seq(start, stop, length.out = n)``: ``start + i * by`` with exact end
    points. evir truncates such sequences (``shape``, ``quant``, ``hill``), so
    the last bit matters."""
    if n <= 1:
        return np.full(n, float(start))
    out = start + np.arange(n) * ((stop - start) / (n - 1))
    out[[0, -1]] = start, stop
    return out


def r_pow(x: float, y: float) -> float:
    """R's ``x^y`` for scalars: Inf on overflow and NaN on a domain error, where
    ``math.pow`` raises."""
    try:
        return math.pow(x, y)
    except OverflowError:
        return math.inf
    except ValueError:
        return math.nan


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


def fmingr(fn: Callable, p: np.ndarray, ndeps: np.ndarray) -> np.ndarray:
    """R's numerical gradient for ``optim`` (``fmingr`` in optim.c, no bounds,
    unit parscale): central differences with absolute steps ``ndeps``."""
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


def optimhess(fn: Callable[[np.ndarray], float], par, ndeps=1e-3) -> np.ndarray:
    """R's ``optimHess`` (also what ``optim(..., hessian = TRUE)`` returns).

    The Hessian is the central difference, with *absolute* step ``ndeps``,
    of a numerical gradient that itself uses central differences with the same
    step; the result is symmetrised. evir's standard errors are
    ``sqrt(diag(solve(H)))`` with this H, so they depend on the step.
    """
    p = np.asarray(par, dtype=float)
    k = p.size
    nd = np.broadcast_to(np.asarray(ndeps, dtype=float), (k,)).copy()
    hess = np.empty((k, k))
    dpar = p.copy()
    for i in range(k):
        eps = nd[i]
        dpar[i] = p[i] + eps
        df1 = fmingr(fn, dpar, nd)
        dpar[i] = p[i] - eps
        df2 = fmingr(fn, dpar, nd)
        hess[i, :] = (df1 - df2) / (2 * eps)
        dpar[i] = p[i]
    return 0.5 * (hess + hess.T)


def _fmm_spline_coef(x: np.ndarray, y: np.ndarray):
    """``fmm_spline`` from R's splines.c (Forsythe, Malcolm & Moler end
    conditions), for ``n >= 2`` points: ``(b, c, d)`` such that on
    ``[x[i], x[i+1]]`` the spline is ``y[i] + b[i] t + c[i] t^2 + d[i] t^3``,
    ``t = u - x[i]``."""
    n = x.size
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


def spline(x, y, n: int) -> tuple[np.ndarray, np.ndarray]:
    """R's ``spline(x, y, n, method = "fmm")``: ``(xout, yout)`` at ``n`` equally
    spaced points over the range of ``x``. As in R, NaN pairs are dropped and
    the ``y`` of tied ``x`` averaged; outside the knots the end cubics extend."""
    xs, ys = _regularize_mean(x, y)
    if xs.size == 0:
        raise ValueError("zero non-NA points")
    xout = seq_length(xs[0], xs[-1], n)
    if xs.size == 1:
        return xout, np.full(n, ys[0])
    b, c, d = _fmm_spline_coef(xs, ys)
    i = np.clip(np.searchsorted(xs, xout, side="right") - 1, 0, xs.size - 1)
    dx = xout - xs[i]
    return xout, ys[i] + dx * (b[i] + dx * (c[i] + dx * d[i]))


def _lowest(x, y, n, xs, nleft, nright, userw, rw):
    # R's lowest() (src/library/stats/src/lowess.c); 0-based indices
    rng = x[n - 1] - x[0]
    h = max(xs - x[nleft], x[nright] - xs)
    h9, h1 = 0.999 * h, 0.001 * h
    idx = np.arange(nleft, n)
    r = np.abs(x[idx] - xs)
    stop = np.flatnonzero((r > h9) & (x[idx] > xs))
    end = idx[stop[0]] if stop.size else n  # exclusive; picks up ties on the right
    j = np.arange(nleft, end)
    r = r[: end - nleft]
    wj = np.where(r <= h1, 1.0, (1.0 - (r / h) ** 3) ** 3) if h > 0 else np.ones(r.size)
    wj = np.where(r <= h9, wj, 0.0)
    if userw:
        wj = wj * rw[j]
    a = float(np.sum(wj))
    if a <= 0:
        return None
    wj = wj / a
    if h > 0:
        a = float(np.sum(wj * x[j]))
        b = xs - a
        c = float(np.sum(wj * (x[j] - a) * (x[j] - a)))
        if math.sqrt(c) > 0.001 * rng:
            b /= c
            wj = wj * (b * (x[j] - a) + 1.0)
    return float(np.sum(wj * y[j]))


def lowess(x, y=None, f: float = 2 / 3, iter: int = 3, delta: float | None = None):
    """R's ``lowess`` (Cleveland's robust locally weighted regression, the
    ``clowess`` algorithm). Returns ``(x_sorted, fitted)``. Sums are pairwise
    rather than sequential, so results agree with R to ~1e-12, not bit for bit."""
    if y is None:
        y = np.asarray(x, dtype=float)
        x = np.arange(1, y.size + 1, dtype=float)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    o = np.argsort(x, kind="stable")
    x, y = x[o], y[o]
    n = x.size
    if n < 2:
        return x, y.copy()
    if delta is None:
        delta = 0.01 * (x[-1] - x[0])
    ys = np.empty(n)
    ns = max(2, min(n, int(f * n + 1e-7)))
    rw = np.ones(n)
    it = 1
    while it <= iter + 1:
        nleft, nright, last, i = 0, ns - 1, -1, 0
        while True:
            if nright < n - 1:
                d1 = x[i] - x[nleft]
                d2 = x[nright + 1] - x[i]
                if d1 > d2:
                    nleft += 1
                    nright += 1
                    continue
            v = _lowest(x, y, n, x[i], nleft, nright, it > 1, rw)
            ys[i] = y[i] if v is None else v
            if last < i - 1:
                denom = x[i] - x[last]
                for j in range(last + 1, i):
                    alpha = (x[j] - x[last]) / denom
                    ys[j] = alpha * ys[i] + (1.0 - alpha) * ys[last]
            last = i
            cut = x[last] + delta
            i = last + 1
            while i < n:
                if x[i] > cut:
                    break
                if x[i] == x[last]:
                    ys[i] = ys[last]
                    last = i
                i += 1
            i = max(last + 1, i - 1)
            if last >= n - 1:
                break
        res = y - ys
        sc = float(np.sum(np.abs(res))) / n
        if it > iter:
            break
        ar = np.sort(np.abs(res))
        m1 = n // 2
        cmad = 3.0 * (ar[m1] + ar[n - m1 - 1]) if n % 2 == 0 else 6.0 * ar[m1]
        if cmad < 1e-7 * sc:
            break
        c9, c1 = 0.999 * cmad, 0.001 * cmad
        r = np.abs(res)
        rw = np.where(r <= c1, 1.0, np.where(r <= c9, (1.0 - (r / cmad) ** 2) ** 2, 0.0))
        it += 1
    return x, ys


def acf(x, lag_max: int | None = None) -> np.ndarray:
    """R's ``acf(x, type = "correlation")``: autocorrelations at lags
    ``0..lag_max`` (default ``10 log10(n)``, at most ``n − 1``)."""
    x = np.asarray(x, dtype=float)
    n = x.size
    if lag_max is None:
        lag_max = int(math.floor(10 * math.log10(n)))
    lag_max = int(min(lag_max, n - 1))
    d = x - x.mean()
    c = np.array([np.dot(d[: n - k], d[k:]) / n for k in range(lag_max + 1)])
    return c / c[0]
