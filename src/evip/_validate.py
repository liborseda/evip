"""Argument checks shared by the public functions.

They turn what used to surface as ``ZeroDivisionError``, ``OverflowError``,
``TypeError`` or "function cannot be evaluated at initial parameters" into a
``ValueError`` that says what is wrong (see ``docs/differences.md``, "Input
checks").

Samples with no more observations than the model has parameters are rejected
when ``legacy=False``, and a :class:`SmallSampleWarning` is given for samples
that are small but not hopeless. With ``legacy=True`` only inputs that make
evir itself fail are rejected, so that evir's numbers are reproduced whenever
evir returns any.
"""

from __future__ import annotations

import math
import warnings

import numpy as np

__all__ = ["SmallSampleWarning", "MIN_MAXIMA_GEV", "MIN_MAXIMA_GUMBEL",
           "MIN_EXCEEDANCES_GPD", "MIN_EXCEEDANCES_POT", "RELIABLE_MAXIMA",
           "RELIABLE_EXCEEDANCES", "finite_values", "check_prob", "check_conf",
           "check_count", "check_k_blocks", "warn_small"]

# Number of parameters + 1. At 3 block maxima 93-95% of simulated GEV fits are
# degenerate (sigma ~ 0, no standard errors); at 3 exceedances 70-78% of GPD fits.
MIN_MAXIMA_GEV = 4
MIN_MAXIMA_GUMBEL = 3
MIN_EXCEEDANCES_GPD = 3
MIN_EXCEEDANCES_POT = 4
# Below these sizes 7-30% of simulated fits are still degenerate (GEV at 10
# maxima: 7-17%; GPD at 10 exceedances: 17-28%); from 15 on it is rare.
RELIABLE_MAXIMA = 15
RELIABLE_EXCEEDANCES = 15


class SmallSampleWarning(UserWarning):
    """The sample is small enough that the maximum-likelihood fit is often
    degenerate. Filter it with ``warnings.simplefilter("ignore",
    evip.SmallSampleWarning)``."""


def finite_values(x, what: str = "data") -> np.ndarray:
    """``x`` as a float vector without NaN; infinite values are an error."""
    a = np.asarray(x, dtype=float).ravel()
    a = a[~np.isnan(a)]
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{what} contain infinite values")
    return a


def _bad(values, ok) -> str:
    values = np.asarray(values, dtype=float).ravel()
    shown = values[~ok.ravel()][:3]
    return ", ".join(f"{v:g}" for v in shown)


def check_prob(p, name: str = "p") -> np.ndarray:
    """``p`` as a float array, all values strictly between 0 and 1 (NaN is not)."""
    a = np.asarray(p, dtype=float)
    ok = (a > 0) & (a < 1)
    if a.size == 0 or not ok.all():
        raise ValueError(f"{name} must be strictly between 0 and 1"
                         + (f", got {_bad(a, ok)}" if a.size else ""))
    return a


def check_conf(conf, name: str = "conf", *, allow_zero: bool = False) -> float:
    """A confidence level in (0, 1); with ``allow_zero`` also 0 or None, which
    evir's ``ci`` arguments use for "no interval" (returned as 0.0)."""
    if allow_zero and (conf is None or conf == 0):
        return 0.0
    c = float(conf)
    if not 0 < c < 1:  # NaN fails too
        raise ValueError(f"{name} must be strictly between 0 and 1"
                         + (" (or 0 for no interval)" if allow_zero else "")
                         + f", got {c:g}")
    return c


def check_count(n: int, minimum: int, what: str, detail: str = "") -> None:
    """``ValueError`` unless there are at least ``minimum`` of ``what``."""
    if n < minimum:
        raise ValueError(f"{what}: at least {minimum} needed, got {n}{detail}")


def warn_small(n: int, reliable: int, what: str, *, stacklevel: int = 3) -> None:
    """:class:`SmallSampleWarning` when ``n < reliable``."""
    if n < reliable:
        warnings.warn(f"only {n} {what}: the maximum-likelihood fit is unreliable below about "
                      f"{reliable} and often degenerate (sigma near 0, no standard errors)",
                      SmallSampleWarning, stacklevel=stacklevel)


def check_k_blocks(k_blocks) -> float:
    """A return period in blocks: a finite number greater than 1."""
    k = float(k_blocks)
    if not (math.isfinite(k) and k > 1):
        raise ValueError(f"k_blocks must be a number greater than 1, got {k:g}")
    return k
