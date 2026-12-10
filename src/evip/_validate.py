"""Argument checks of the public functions: a ``ValueError`` that says what is
wrong instead of a failure deep inside (``docs/differences.md``, "Input
checks"). With ``legacy=True`` only inputs that make evir fail are rejected."""

from __future__ import annotations

import os
import sys
import warnings
from types import FrameType

import numpy as np

_PACKAGE_DIR = os.path.dirname(__file__) + os.sep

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
    """The sample is so small that the maximum-likelihood fit is often degenerate."""


def warn(message: str, category: type[Warning] = UserWarning) -> None:
    """``warnings.warn`` attributed to the line that called into evip, however
    deep inside evip the cause lies."""
    level, depth = 2, 2
    frame: FrameType | None = sys._getframe(1)
    while frame is not None:
        if frame.f_code.co_filename.startswith(_PACKAGE_DIR):
            level = depth + 1
        frame, depth = frame.f_back, depth + 1
    warnings.warn(message, category, stacklevel=level)


def finite_values(x, what: str = "data") -> np.ndarray:
    """``x`` as a float vector without NaN; infinite values are an error."""
    a = np.asarray(x, dtype=float).ravel()
    a = a[~np.isnan(a)]
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{what} contain infinite values")
    return a


def check_prob(p, name: str = "p") -> np.ndarray:
    """``p`` as a float array, all values strictly between 0 and 1 (NaN is not)."""
    a = np.asarray(p, dtype=float)
    ok = (a > 0) & (a < 1)
    if a.size == 0 or not ok.all():
        bad = ", ".join(f"{v:g}" for v in a[~ok][:3])
        raise ValueError(f"{name} must be strictly between 0 and 1"
                         + (f", got {bad}" if bad else ""))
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


def check_choice(value, choices: tuple, name: str) -> None:
    """``ValueError`` unless ``value`` is one of ``choices``."""
    if value not in choices:
        *rest, last = map(repr, choices)
        raise ValueError(f"{name} must be {', '.join(rest)} or {last}, got {value!r}")


def check_count(n: int, minimum: int, what: str, detail: str = "") -> None:
    """``ValueError`` unless there are at least ``minimum`` of ``what``."""
    if n < minimum:
        raise ValueError(f"{what}: at least {minimum} needed, got {n}{detail}")


def warn_small(n: int, reliable: int, what: str) -> None:
    """:class:`SmallSampleWarning` when ``n < reliable``."""
    if n < reliable:
        warn(f"only {n} {what}: the maximum-likelihood fit is unreliable below about "
             f"{reliable} and often degenerate (sigma near 0, no standard errors)",
             SmallSampleWarning)


def warn_irregular(xi: float) -> None:
    """Warn when ``xi < -0.5``, where the maximum-likelihood estimator is not
    regular (Smith 1985): its standard errors are not valid (B22)."""
    if xi < -0.5:
        warn(f"xi = {xi:.3g} < -0.5: the maximum-likelihood estimator is not regular "
             "there, so its standard errors are not valid")
