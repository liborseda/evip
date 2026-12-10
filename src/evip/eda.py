"""Exploratory data analysis (evir ``eda.R``). Each function returns the
numbers evir plots (:mod:`evip.plot` draws them), so evir's plot-only arguments
(``reverse``, ``auto.scale``, ``labels``, ``alog``, ``line``, ``do.plot``) are
not taken."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from ._rcompat import ppoints, r_cumsum, r_log, r_mean, r_pow
from ._validate import check_choice, check_conf, check_count, check_prob, warn
from .distributions import qgpd
from .utils import as_series, block_maxima, findthresh

__all__ = ["emplot", "meplot", "qplot", "QPlot", "hill", "records", "exindex"]


def _clean(data) -> np.ndarray:
    x = np.asarray(data, dtype=float).ravel()
    return x[~np.isnan(x)]


def _libm(f, x) -> np.ndarray:
    """``f`` elementwise in R's (libm's) arithmetic, which numpy's vectorised
    ufuncs do not always match in the last bit."""
    return np.array([f(v) for v in np.asarray(x, dtype=float)], dtype=float)


# ---------------------------------------------------------------- emplot
def emplot(data) -> pd.DataFrame:
    """Empirical survival function: ``x`` sorted, ``y = 1 - ppoints(n)``.

    evir plots it on log scales (``alog = "x"`` by default) to check for
    Pareto-like (straight line on log-log) tails.
    """
    x = np.sort(_clean(data))
    return pd.DataFrame({"x": x, "y": 1 - ppoints(x.size)})


# ---------------------------------------------------------------- meplot
def meplot(data, omit: int = 3, *, legacy: bool = False) -> pd.DataFrame:
    """Sample mean excess function ``e(u) = mean(X - u | X > u)``.

    One point per distinct data value ``u`` (except the largest), in
    increasing order. ``omit`` drops that many points at the top, where
    the mean is over very few excesses. An upward trend suggests a heavy
    (ξ > 0) tail, and a linear trend above some ``u`` suggests a GPD tail there.

    evir drops one point fewer than ``omit`` asks for, and with ``omit = 0``
    adds a NaN point. ``legacy=True`` reproduces this (B13).
    """
    x = np.sort(_clean(data))
    n = x.size
    points = np.unique(x)
    # number of observations strictly above each distinct value
    n_excess = n - np.searchsorted(x, points, side="right")
    points, n_excess = points[:-1], n_excess[:-1]  # drop the maximum (0 excesses)
    csum = r_cumsum(x[::-1])  # sum of the j largest = csum[j - 1]
    excess = csum[n_excess - 1] - n_excess * points
    y = excess / n_excess
    if legacy:
        m = points.size + 1 - omit  # R: points[1:(nl - omit)], nl = #points + 1
        pad = max(m - points.size, 0)
        xx = np.concatenate([points[:m], np.full(pad, np.nan)]) if m > 0 else points[:0]
        yy = np.concatenate([y[:m], np.full(pad, np.nan)]) if m > 0 else y[:0]
    else:
        if omit < 0:
            raise ValueError("omit must be >= 0")
        m = max(points.size - omit, 0)
        xx, yy = points[:m], y[:m]
    return pd.DataFrame({"threshold": xx, "mean_excess": yy})


# ----------------------------------------------------------------- qplot
@dataclass
class QPlot:
    """QQ-plot data from :func:`qplot`: ordered data against model quantiles,
    plus the least-squares line ``y = intercept + slope * x`` evir draws."""

    x: np.ndarray
    y: np.ndarray
    xi: float
    intercept: float
    slope: float

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame({"x": self.x, "y": self.y})


def qplot(data, xi: float = 0.0, trim: float | None = None,
          threshold: float | None = None, *, legacy: bool = False) -> QPlot:
    """QQ-plot against the exponential (``xi = 0``) or a GPD with shape ``xi``.

    Data below ``threshold`` (kept: ``>= threshold``) and at or above ``trim``
    are removed first. Concave departure from a straight line against the
    exponential means a heavier tail than exponential.
    """
    x = _clean(data)
    if threshold is not None:
        x = x[x >= threshold]
    if trim is not None:
        x = x[x < trim]
    x = np.sort(x)
    pp = ppoints(x.size)
    y = -_libm(math.log1p, -pp) if xi == 0 else np.asarray(qgpd(pp, xi, legacy=legacy))
    slope, intercept = np.polyfit(x, y, 1) if x.size > 1 else (math.nan, math.nan)
    return QPlot(x=x, y=y, xi=xi, intercept=float(intercept), slope=float(slope))


# ------------------------------------------------------------------ hill
def hill(data, option: str = "alpha", start: int = 15, end: int | None = None,
         p: float | None = None, ci: float = 0.95, *, legacy: bool = False) -> pd.DataFrame:
    """Hill estimates from k = ``end`` down to ``start`` upper order statistics.

    ``option`` is ``"alpha"`` (tail index), ``"xi"`` (= 1/alpha) or
    ``"quantile"`` (the Hill quantile at probability ``p``). As in evir, only
    positive observations are used: ``xi_k = mean(log X_(1..k)) - log X_(k)``,
    standard error ``estimate / sqrt(k)``, normal ``ci`` band (not for
    quantiles). Columns: ``k``, ``threshold``, ``estimate``, ``se``, ``lower``,
    ``upper``.

    evir's quantile uses the number of positive observations for ``n`` (B12)
    and gives NaN rows beyond it (B5); ``legacy=True`` reproduces both.
    """
    check_choice(option, ("alpha", "xi", "quantile"), "option")
    if option == "quantile":
        if p is None:
            raise ValueError("Input a value for the probability p")
        p = float(check_prob(p))
    else:
        p = math.nan  # only "quantile" uses p
    ci = check_conf(ci, "ci", allow_zero=True)
    x_all = _clean(data)
    ordered = np.sort(x_all)[::-1]
    ordered = ordered[ordered > 0]
    n = ordered.size
    check_count(n, 2, "hill needs positive observations")
    n_q = n if legacy else x_all.size
    if option == "quantile" and p < 1 - start / n_q:
        warn(f"p is below 1 - start/n = {1 - start / n_q:.5g}; estimates extrapolate "
             "below the threshold", RuntimeWarning)
    k = np.arange(1, n + 1)
    loggs = _libm(math.log, ordered)
    avesumlog = r_cumsum(loggs) / k
    xihat = np.concatenate([[np.nan], (avesumlog - loggs)[1:]])
    with np.errstate(divide="ignore", invalid="ignore"):
        alphahat = 1 / xihat
        if option == "alpha":
            y = alphahat
        elif option == "xi":
            y = xihat
        else:
            y = ordered * np.array([r_pow(b, e) for b, e in zip((n_q * (1 - p)) / k,
                                                                 -1 / alphahat)])
    ses = y / np.sqrt(k)
    if end is None:
        end = n
    top, start = int(min(end, x_all.size if legacy else n)), int(start)
    step = 1 if top < start else -1  # R's top:start runs either way
    ks = np.arange(top, start + step, step)
    if not legacy:
        ks = ks[ks <= n]  # B5
    sel = np.minimum(ks, n + 1) - 1  # R: an index beyond n gives NA
    est, se = np.append(y, np.nan)[sel], np.append(ses, np.nan)[sel]
    if ci and option != "quantile":
        qq = stats.norm.ppf(1 - (1 - ci) / 2)
        lower, upper = est - se * qq, est + se * qq
    else:
        lower = upper = np.full(ks.size, np.nan)
    return pd.DataFrame({"k": ks, "threshold": findthresh(x_all, np.minimum(ks, x_all.size)),
                         "estimate": est, "se": se, "lower": lower, "upper": upper})


# --------------------------------------------------------------- records
def records(data, conf_level: float = 0.95) -> pd.DataFrame:
    """Development of records (running maxima) compared with the iid expectation.

    Columns: ``number`` (record count), ``record`` (its value), ``trial``
    (1-based index where it occurred), ``expected`` (expected number of records
    by that trial for iid data, the harmonic number), ``se``, and the normal
    band ``lower``/``upper`` at ``conf_level`` that evir plots (lower bounded
    by 1). NaN observations are dropped first.
    """
    z = stats.norm.ppf(0.5 + check_conf(conf_level, "conf_level") / 2)
    x = _clean(data)
    i = np.arange(1, x.size + 1)
    expected = r_cumsum(1 / i)
    se = np.sqrt(expected - r_cumsum(1 / (i * i)))
    # the running maximum never decreases, so its sorted distinct values are the
    # records in order, each first reached at index `first`
    record, first = np.unique(np.maximum.accumulate(x), return_index=True)
    expected, se = expected[first], se[first]
    return pd.DataFrame({"number": np.arange(1, record.size + 1), "record": record,
                         "trial": first + 1, "expected": expected, "se": se,
                         "lower": np.maximum(expected - z * se, 1),
                         "upper": expected + z * se})


# --------------------------------------------------------------- exindex
def exindex(data, block: int | str, start: int = 5, end: int | None = None, *,
            legacy: bool = False) -> pd.DataFrame:
    """Extremal index estimates by the blocks method, over a range of thresholds.

    For each threshold ``un`` (the distinct block maxima, except the largest)
    with ``start <= K < end``: ``K`` blocks and ``N`` observations exceed
    ``un``, and

    * ``theta = log(1 - K/k) / (r log(1 - N/n))``  (evir's plotted estimate)
    * ``theta2 = K / N``  (the simple blocks estimator)

    where ``r`` is the block size and ``k = round(n / r)``. ``block`` is a block
    size or a calendar period (needs a ``DatetimeIndex``). For calendar periods
    ``r`` is the mean length of the blocks except the first and last (which may
    be incomplete).

    Columns ``N``, ``K``, ``un``, ``theta2``, ``theta``; ``r`` and ``k`` are in
    ``.attrs``. evir orders calendar blocks by string key and so averages the
    wrong ones for ``r`` (B4); ``legacy=True`` reproduces that.
    """
    s = as_series(data)
    sorted_desc = np.sort(_clean(s))[::-1]
    n = sorted_desc.size
    bmax, lengths = block_maxima(s, block, legacy=legacy)
    if isinstance(block, str):  # R: lengths[2:(nb - 1)], which is all of them for nb = 2
        r = round(r_mean(lengths[1:-1] if lengths.size > 2 else lengths))
    else:
        r = int(block)
    k = round(n / r)
    bsorted = np.sort(bmax[~np.isnan(bmax)])[::-1]  # R drops the NA maxima
    un = np.unique(bsorted)[::-1][1:]
    K = np.array([np.count_nonzero(bsorted > u) for u in un])
    N = np.array([np.count_nonzero(sorted_desc > u) for u in un])
    if end is None:
        end = k
    cond = (K < end) & (K >= start)
    un, K, N = un[cond], K[cond], N[cond]
    with np.errstate(divide="ignore", invalid="ignore"):
        theta2 = K / N
        theta = _libm(r_log, 1 - K / k) / (r * _libm(r_log, 1 - N / n))
    out = pd.DataFrame({"N": N, "K": K, "un": un, "theta2": theta2, "theta": theta})
    out.attrs.update(r=r, k=k, block=block)
    return out
