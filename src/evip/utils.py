"""Threshold selection and declustering (evir's ``second.R``)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ._validate import warn

__all__ = ["findthresh", "decluster", "block_maxima"]


def findthresh(data, ne) -> float | np.ndarray:
    """Threshold giving (about) ``ne`` exceedances, as evir's ``findthresh``.

    Returns the largest distinct data value strictly below the ``ne``-th
    largest observation, so that ``data > threshold`` keeps the ``ne``
    largest values and any ties with the ``ne``-th one. If the ``ne``-th
    largest value is the minimum, the minimum itself is returned, as in R.

    ``ne`` may be a scalar or an array. NaNs in ``data`` are dropped, as R's
    ``sort`` does. Unlike R, which returns ``NA``, values of ``ne`` outside
    ``1..len(data)`` raise ``ValueError``.
    """
    x = np.asarray(data, dtype=float).ravel()
    x = np.sort(x[~np.isnan(x)])[::-1]
    ne_arr = np.asarray(ne)
    if not np.issubdtype(ne_arr.dtype, np.number) or np.any(ne_arr != np.floor(ne_arr)):
        raise ValueError("ne must be integer-valued")
    ne_int = ne_arr.astype(int)
    if np.any((ne_int < 1) | (ne_int > x.size)):
        raise ValueError(f"ne must be between 1 and {x.size}")
    thresholds = np.unique(x)[::-1]  # distinct values, decreasing
    # position of the ne-th largest value among the distinct values
    pos = np.searchsorted(-thresholds, -x[ne_int - 1])
    out = thresholds[np.minimum(pos + 1, thresholds.size - 1)]
    return float(out) if out.ndim == 0 else out


def as_series(data) -> pd.Series:
    """Coerce data to a float Series.

    A :class:`pandas.Series` or one-column DataFrame keeps its index; anything
    else gets a ``RangeIndex``, the equivalent of R's ``times = 1:n``.
    """
    if isinstance(data, pd.DataFrame):
        if data.shape[1] != 1:
            raise ValueError(f"data must be a single series, got {data.shape[1]} columns")
        data = data.iloc[:, 0]
    if isinstance(data, pd.Series):
        return data.astype(float)
    return pd.Series(np.asarray(data, dtype=float).ravel())


def time_ordered(s: pd.Series, what: str = "data") -> pd.Series:
    """``s`` sorted by its index (the observation times).

    evir's time series are ordered by construction, and its gaps, span and
    clusters assume it; a pandas Series need not be. An unsorted index is
    sorted (stable, so equal times keep their order) with a ``UserWarning``,
    instead of silently giving numbers that depend on the row order (B18).
    Missing times, and an index that holds no times, are an error.
    """
    if not (isinstance(s.index, pd.DatetimeIndex) or pd.api.types.is_numeric_dtype(s.index)):
        raise TypeError(f"the {what} must be indexed by time: a DatetimeIndex or numbers, "
                        f"not {type(s.index).__name__} of {s.index.dtype}")
    if s.index.hasnans:
        raise ValueError(f"the time index of the {what} contains missing values")
    if s.index.is_monotonic_increasing:
        return s
    warn(f"the index of the {what} is not sorted in increasing order; sorting by time")
    return s.sort_index(kind="stable")


def time_gaps(index: pd.Index) -> np.ndarray:
    """Gaps between consecutive observation times.

    With a ``DatetimeIndex`` the gaps are in **days** (fractional), like R's
    ``difftime(..., units = "days")``. Otherwise they are plain differences of
    the index values.
    """
    if isinstance(index, pd.DatetimeIndex):
        # unit-independent (pandas may store s, ms, us or ns)
        return np.asarray((index[1:] - index[:-1]) / pd.Timedelta(days=1), dtype=float)
    return np.diff(np.asarray(index, dtype=float))


def decluster(series, run: float) -> pd.Series:
    """Runs declustering, as evir's ``decluster``.

    Observations closer together than ``run`` belong to one cluster (a new
    cluster starts when the gap to the previous observation is
    ``> run``). For each cluster the largest value (the first one, if tied) is
    kept with its time.

    ``series`` is normally the exceedances of a threshold, as a Series indexed
    by date (gaps in days) or by numeric time. A plain array is treated as
    observed at times ``0, 1, …``. R stops in that case, since it requires a
    ``times`` attribute. NaN observations are ignored.

    Raises ``ValueError`` if there is at most one gap longer than ``run``
    (R: "Decluster parameter too large"). R's ``picture = TRUE`` is
    :func:`evip.plot.plot_decluster`.
    """
    s = time_ordered(as_series(series), "series").dropna()
    if run is None or not np.isfinite(run):
        raise ValueError("run must be a finite number")
    gaps = time_gaps(s.index)
    longgaps = gaps > run
    if longgaps.sum() <= 1:
        raise ValueError("Decluster parameter too large")
    cluster = np.concatenate([[0], np.cumsum(longgaps)])
    values = s.to_numpy()
    starts = np.flatnonzero(np.diff(cluster, prepend=-1))
    keep = np.array([st + np.argmax(seg)
                     for st, seg in zip(starts, np.split(values, starts[1:]))])
    return s.iloc[keep]


_PERIODS = ("semester", "quarter", "month", "year")


def block_maxima(data, block, *, legacy: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Split ``data`` into blocks and return ``(maxima, lengths)``.

    ``block`` is either a block size (consecutive observations; the last block
    may be shorter) or a calendar period: ``"semester"``, ``"quarter"``,
    ``"month"`` or ``"year"``. Calendar periods need a ``DatetimeIndex``.

    Calendar blocks are returned in chronological order. evir orders them by
    the string key ``paste(year - 1900, period)``, so for example October comes
    before February. ``legacy=True`` reproduces that order (C-locale
    collation), as in ``docs/differences.md`` B4.

    NaN observations are ignored, and blocks without a valid observation are
    dropped with a warning. R's ``max`` would make a block's maximum NA, so
    evir's fit then fails; ``legacy=True`` propagates NaN like R. ``lengths``
    counts the rows of each block, NaN included.
    """
    s = as_series(data)
    values = s.to_numpy()
    if isinstance(block, str):
        if block not in _PERIODS:
            raise ValueError(f"unknown time period {block!r}; use one of {_PERIODS}")
        if not isinstance(s.index, pd.DatetimeIndex):
            raise TypeError("calendar blocks need a Series with a DatetimeIndex")
        year = s.index.year.to_numpy() - 1900
        mon = s.index.month.to_numpy() - 1
        period = {"semester": mon // 6, "quarter": mon // 3, "month": mon,
                  "year": np.zeros_like(mon)}[block]
        if legacy and block != "year":
            keys = np.array([f"{y} {p}" for y, p in zip(year, period)])
        else:
            keys = year * 12 + period
        uniq, inv = np.unique(keys, return_inverse=True)  # sorted keys
    else:
        size = int(block)
        if size != block or size < 1:
            raise ValueError("block must be a positive integer or a calendar period")
        inv = np.arange(values.size) // size
        uniq = np.unique(inv)
    maxima = np.full(uniq.size, -np.inf)
    lengths = np.bincount(inv, minlength=uniq.size)
    if legacy:
        with np.errstate(invalid="ignore"):  # as R's max: one NaN makes the maximum NaN
            np.maximum.at(maxima, inv, values)
        return maxima, lengths
    np.fmax.at(maxima, inv, values)  # NaN observations are ignored
    seen = np.bincount(inv, weights=(~np.isnan(values)).astype(float), minlength=uniq.size) > 0
    if not seen.all():
        warn(f"{int((~seen).sum())} block(s) have no valid observation and are dropped")
        maxima, lengths = maxima[seen], lengths[seen]
    return maxima, lengths
