"""Exploratory data analysis (evir ``eda.R``).

Each function returns the numbers evir plots; the matplotlib drawing comes in
phase 7. Plot-only arguments of evir (``reverse``, ``auto.scale``, ``labels``,
``alog``, ``line``, ``do.plot``) are therefore not taken here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from ._rcompat import ppoints
from .distributions import qgpd
from ._validate import check_conf, check_prob
from .utils import as_series, block_maxima, findthresh

__all__ = ["emplot", "meplot", "qplot", "QPlot", "hill", "records", "exindex"]


def _clean(data) -> np.ndarray:
    x = np.asarray(data, dtype=float).ravel()
    return x[~np.isnan(x)]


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
    csum = np.cumsum(x[::-1])  # sum of the j largest = csum[j - 1]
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
    y = -np.log1p(-pp) if xi == 0 else np.asarray(qgpd(pp, xi, legacy=legacy))
    slope, intercept = np.polyfit(x, y, 1) if x.size > 1 else (math.nan, math.nan)
    return QPlot(x=x, y=y, xi=xi, intercept=float(intercept), slope=float(slope))


# ------------------------------------------------------------------ hill
def hill(data, option: str = "alpha", start: int = 15, end: int | None = None,
         p: float | None = None, ci: float = 0.95, *, legacy: bool = False) -> pd.DataFrame:
    """Hill estimates for k = ``end``, ``end - 1``, ..., ``start`` upper order statistics.

    option
        ``"alpha"`` (tail index), ``"xi"`` (= 1/alpha) or ``"quantile"``
        (the Hill quantile estimate at probability ``p``).

    Only the positive observations are used, as in evir. The estimator is the
    one in Embrechts, Klüppelberg & Mikosch (1997, §6.4) that evir implements,
    ``xi_k = mean(log X_(1..k)) - log X_(k)``, with standard error
    ``estimate / sqrt(k)`` and a normal ``ci`` band (not for quantiles).

    Returns a DataFrame with columns ``k``, ``threshold`` (from
    :func:`findthresh`), ``estimate``, ``se``, ``lower``, ``upper``.

    Differences from evir (``legacy=True`` reproduces evir):

    * B12: the quantile estimate ``X_(k) (n (1 - p) / k) ** -xi`` uses the full
      sample size ``n``; evir uses the number of *positive* observations, which
      is wrong whenever the data contain non-positive values (returns, for
      example).
    * B5: ``end`` is capped at the number of positive observations (evir gives
      NaN rows beyond it).
    """
    if option not in ("alpha", "xi", "quantile"):
        raise ValueError("option must be 'alpha', 'xi' or 'quantile'")
    if option == "quantile" and p is None:
        raise ValueError("Input a value for the probability p")
    if option == "quantile":
        p = float(check_prob(p))
    ci = check_conf(ci, "ci", allow_zero=True)
    x_all = _clean(data)
    ordered = np.sort(x_all)[::-1]
    ordered = ordered[ordered > 0]
    n = ordered.size
    n_q = n if legacy else x_all.size
    k = np.arange(1, n + 1)
    loggs = np.log(ordered)
    avesumlog = np.cumsum(loggs) / k
    xihat = np.concatenate([[np.nan], (avesumlog - loggs)[1:]])
    alphahat = 1 / xihat
    with np.errstate(divide="ignore", invalid="ignore"):
        if option == "alpha":
            y = alphahat
        elif option == "xi":
            y = xihat
        else:
            y = ordered * ((n_q * (1 - p)) / k) ** (-1 / alphahat)
    ses = y / np.sqrt(k)
    if end is None:
        end = n
    top = min(end, x_all.size) if legacy else min(end, n)
    ks = np.arange(int(top), int(start) - 1, -1) if top >= start else np.arange(int(top), int(start) + 1)
    pad = lambda a: np.concatenate([a, [np.nan]])  # R: index beyond n gives NA
    sel = np.minimum(ks, n + 1) - 1
    est, se = pad(y)[sel], pad(ses)[sel]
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
    by 1).
    """
    x = np.asarray(data, dtype=float).ravel()
    n = x.size
    i = np.arange(1, n + 1)
    record = np.maximum.accumulate(x)
    expected = np.cumsum(1 / i)
    se = np.sqrt(expected - np.cumsum(1 / i ** 2))
    new = np.concatenate([[True], record[1:] != record[:-1]])
    trial = i[new]
    expected, se = expected[new], se[new]
    z = stats.norm.ppf(0.5 + check_conf(conf_level, "conf_level") / 2)
    return pd.DataFrame({"number": np.arange(1, trial.size + 1), "record": record[new],
                         "trial": trial, "expected": expected, "se": se,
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

    The returned DataFrame has columns ``N``, ``K``, ``un``, ``theta2``,
    ``theta``; ``r`` and ``k`` are in ``.attrs``.

    Difference from evir (B4): evir takes the "first and last" blocks in the
    order of its string keys (for months: 0, 1, 10, 11, 2, …), so it averages
    the wrong blocks to get ``r``. evip uses chronological order;
    ``legacy=True`` reproduces evir.
    """
    s = as_series(data)
    x = s.to_numpy()
    x = x[~np.isnan(x)]
    sorted_desc = np.sort(x)[::-1]
    n = sorted_desc.size
    bmax, lengths = block_maxima(s, block, legacy=legacy)
    if isinstance(block, str):
        inner = lengths[1:-1]
        r = int(round(float(np.mean(inner)))) if inner.size else int(lengths.mean())
    else:
        r = int(block)
    k = int(round(n / r))
    bsorted = np.sort(bmax)[::-1]
    un = np.unique(bsorted)[::-1][1:]
    K = np.array([np.count_nonzero(bsorted > u) for u in un])
    N = np.array([np.count_nonzero(sorted_desc > u) for u in un])
    if end is None:
        end = k
    cond = (K < end) & (K >= start)
    un, K, N = un[cond], K[cond], N[cond]
    with np.errstate(divide="ignore", invalid="ignore"):
        theta2 = K / N
        theta = np.log(1 - K / k) / (r * np.log(1 - N / n))
    out = pd.DataFrame({"N": N, "K": K, "un": un, "theta2": theta2, "theta": theta})
    out.attrs.update(r=r, k=k, block=block)
    return out
