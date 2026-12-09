"""Exact ports of the R functions that evir's numbers depend on, down to the
order in which R's C code rounds (sums in sequence, ``long double`` where R
accumulates in it)."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

LDOUBLE = np.longdouble  # R's LDOUBLE: 80-bit on x86-64, double where there is no wider type


def seq_sum(v, dtype=np.float64):
    """``s = 0; for (i ...) s += v[i]`` in ``dtype``: the order R's C loops add
    in (numpy's own sums are pairwise)."""
    v = np.asarray(v)
    return np.cumsum(v, dtype=dtype)[-1] if v.size else dtype(0)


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
    """R's ``x^y`` for scalars (``R_pow``): ``x * x`` for ``y == 2``, else C's
    ``pow`` (``math.pow``), but ``Inf`` (``0^-y``, overflow; signed as ``pow``)
    or ``NaN`` (off the domain) where ``math.pow`` raises, and ``NaN`` for a
    negative base with an infinite exponent, or ``-Inf`` with a non-integer
    one, where ``pow`` gives 0, 1 or ``Inf``."""
    if y == 2.0:
        return x * x
    if x < 0 and (math.isinf(y) or (math.isinf(x) and not float(y).is_integer())):
        return math.nan
    try:
        return math.pow(x, y)
    except OverflowError:
        return -math.inf if x < 0 and y % 2 == 1 else math.inf
    except ValueError:
        return math.inf if x == 0 else math.nan


def r_exp(x: float) -> float:
    """libm ``exp``, with R's ``Inf`` where ``math.exp`` overflows."""
    try:
        return math.exp(x)
    except OverflowError:
        return math.inf


def r_log(x: float) -> float:
    """libm ``log``, with R's ``-Inf`` at 0 and ``NaN`` below, where ``math.log`` raises."""
    return math.log(x) if x > 0 else (-math.inf if x == 0 else math.nan)


def r_sum(v) -> float:
    """R's ``sum`` of doubles (summary.c): added in order in ``long double``."""
    return float(seq_sum(v, LDOUBLE))


def r_cumsum(x) -> np.ndarray:
    """R's ``cumsum`` of doubles (cum.c): running sums in ``long double``, each
    rounded to double."""
    return np.cumsum(np.asarray(x, dtype=float), dtype=LDOUBLE).astype(float)


def r_mean(x) -> float:
    """R's ``mean`` (summary.c): a ``long double`` sum over n, then a
    correction pass."""
    x = np.asarray(x, dtype=float).ravel()
    s = seq_sum(x, LDOUBLE) / x.size
    if np.isfinite(s):
        s += seq_sum(x.astype(LDOUBLE) - s, LDOUBLE) / x.size
    return float(s)


def r_var(x) -> float:
    """R's ``var`` of a vector (cov.c): squared deviations from ``mean(x)``,
    summed in ``long double``, over n - 1."""
    x = np.asarray(x, dtype=float).ravel()
    d = x.astype(LDOUBLE) - r_mean(x)
    return float(seq_sum(d * d, LDOUBLE) / (x.size - 1))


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


@np.errstate(all="ignore")
def optimhess(fn: Callable[[np.ndarray], float], par, ndeps=1e-3) -> np.ndarray:
    """R's ``optimHess`` (also what ``optim(..., hessian = TRUE)`` returns).

    The Hessian is the central difference, with *absolute* step ``ndeps``,
    of a numerical gradient that itself uses central differences with the same
    step; the result is symmetrised. evir's standard errors are
    ``sqrt(diag(solve(H)))`` with this H, so they depend on the step.
    """
    dpar = np.array(par, dtype=float)
    k = dpar.size
    nd = np.broadcast_to(np.asarray(ndeps, dtype=float), (k,)).copy()
    hess = np.empty((k, k))
    for i in range(k):
        eps = nd[i]
        dpar[i] += eps  # R steps in place, so dpar[i] need not return to par[i]
        df1 = fmingr(fn, dpar, nd)
        dpar[i] -= 2 * eps
        df2 = fmingr(fn, dpar, nd)
        hess[i, :] = (df1 - df2) / (2 * eps)
        dpar[i] += eps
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
    # R's regularize.values(x, y, ties = mean): drop NaN pairs, sort by x, average ties
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = ~(np.isnan(x) | np.isnan(y))
    o = np.argsort(x[ok], kind="stable")
    x, y = x[ok][o], y[ok][o]
    ux, first = np.unique(x, return_index=True)
    if ux.size == x.size:
        return x, y
    return ux, np.array([r_mean(g) for g in np.split(y, first[1:])])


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
    yout = np.empty(n)
    i = 0
    for k, u in enumerate(xout):
        # spline_eval keeps its interval while u stays in it, so a knot is
        # evaluated on the piece to its left unless the search restarts
        if u < xs[i] or (i < xs.size - 1 and xs[i + 1] < u):
            i = max(int(np.searchsorted(xs, u, side="right")) - 1, 0)
        dx = u - xs[i]
        yout[k] = ys[i] + dx * (b[i] + dx * (c[i] + dx * d[i]))
    return xout, yout


def _lowest(x, y, n, xs, nleft, nright, userw, rw):
    # R's lowest() (src/library/stats/src/lowess.c); 0-based indices
    rng = x[n - 1] - x[0]
    h = max(xs - x[nleft], x[nright] - xs)
    h9, h1 = 0.999 * h, 0.001 * h
    r = np.abs(x[nleft:] - xs)
    stop = np.flatnonzero((r > h9) & (x[nleft:] > xs))
    end = nleft + stop[0] if stop.size else n  # exclusive; picks up ties on the right
    r, xj = r[: end - nleft], x[nleft:end]
    if h > 0:
        q = r / h
        q = 1.0 - q * q * q
        w = np.where(r <= h1, 1.0, q * q * q)
    else:
        w = np.ones(r.size)
    w = np.where(r <= h9, w, 0.0)
    if userw:
        w = w * rw[nleft:end]
    a = seq_sum(w)
    if a <= 0:
        return None
    w = w / a
    if h > 0:
        a = seq_sum(w * xj)
        c = seq_sum(w * ((xj - a) * (xj - a)))
        if math.sqrt(c) > 0.001 * rng:
            w = w * ((xs - a) / c * (xj - a) + 1.0)
    return float(seq_sum(w * y[nleft:end]))


def lowess(x, y=None, f: float = 2 / 3, iter: int = 3, delta: float | None = None):
    """R's ``lowess`` (Cleveland's robust locally weighted regression, the
    ``clowess`` algorithm). Returns ``(x_sorted, fitted)``."""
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
        if it > iter:
            break
        r = np.abs(y - ys)
        sc = seq_sum(r) / n
        ar = np.sort(r)
        m1 = n // 2
        cmad = 3.0 * (ar[m1] + ar[n - m1 - 1]) if n % 2 == 0 else 6.0 * ar[m1]
        if cmad < 1e-7 * sc:
            break
        c9, c1 = 0.999 * cmad, 0.001 * cmad
        with np.errstate(divide="ignore", invalid="ignore"):  # cmad = 0 takes the outer branches
            q = 1.0 - (r / cmad) ** 2
        rw = np.where(r <= c1, 1.0, np.where(r <= c9, q * q, 0.0))
        it += 1
    return x, ys


def acf(x, lag_max: int | None = None) -> np.ndarray:
    """R's ``acf(x, type = "correlation")``: autocorrelations at lags
    ``0..lag_max`` (default ``10 log10(n)``, at most ``n - 1``)."""
    x = np.asarray(x, dtype=float)
    n = x.size
    if n == 1:
        return np.ones(1)
    if lag_max is None:
        lag_max = math.floor(10 * math.log10(n))
    lag_max = int(min(lag_max, n - 1))
    d = x - float(seq_sum(x, LDOUBLE) / n)  # colMeans
    c = np.array([seq_sum(d[k:] * d[: n - k]) / n for k in range(lag_max + 1)])
    se = math.sqrt(c[0])
    with np.errstate(invalid="ignore"):  # a constant series: 0/0, NaN as in R
        return np.clip(c / (se * se), -1.0, 1.0)
