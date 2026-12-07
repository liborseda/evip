"""Threshold selection and declustering (evir's ``second.R``)."""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["findthresh", "decluster", "as_series", "time_gaps"]


def findthresh(data, ne):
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

    A :class:`pandas.Series` keeps its index; anything else gets a
    ``RangeIndex``, the equivalent of R's ``times = 1:n``.
    """
    if isinstance(data, pd.Series):
        return data.astype(float)
    return pd.Series(np.asarray(data, dtype=float).ravel())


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
    ``times`` attribute.

    Raises ``ValueError`` if there is at most one gap longer than ``run``
    (R: "Decluster parameter too large").

    The diagnostic picture (R's ``picture = TRUE``) is in
    :mod:`evip.plot` (phase 7).
    """
    s = as_series(series)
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
