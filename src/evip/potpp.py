"""Peaks over thresholds as a point process (evir ``potpp.R``).

The diagnostic plots (evir ``plot.potd``) follow in phase 7; the data they
show are available as :meth:`POTFit.gaps` and :meth:`POTFit.residuals`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ._optim import ConvergenceMixin, invert_hessian, minimize_nll, ses_from
from ._rcompat import r_mean, r_var
from ._validate import (MIN_EXCEEDANCES_POT, RELIABLE_EXCEEDANCES, check_count, warn_small)
from .utils import as_series, decluster, findthresh, time_gaps, time_ordered

__all__ = ["POTFit", "pot"]


@dataclass
class POTFit(ConvergenceMixin):
    """Result of :func:`pot` (evir class ``"potd"``).

    ``par_ests`` holds ``xi, sigma, mu`` (the point-process parameters) and
    ``beta = sigma + xi (threshold - mu)``, the GPD scale of the excesses, so
    the fit can be used with :func:`riskmeasures`, :func:`gpd_q` and
    :func:`gpd_sfall`. ``data`` are the (possibly declustered) exceedances
    with their times; ``span`` is the observation period (days for dated
    data) and ``intensity`` the exceedance rate per time unit.
    """

    n: int
    period: tuple
    data: pd.Series
    span: float
    threshold: float
    p_less_thresh: float
    n_exceed: int
    run: float | None
    par_ests: pd.Series
    par_ses: pd.Series
    varcov: np.ndarray
    intensity: float
    nllh_final: float
    convergence: int  # R's optim code (0 = success)
    legacy: bool = False

    def gaps(self) -> np.ndarray:
        """Gaps between exceedances scaled by the intensity: Exp(1) if the
        exceedance times follow a homogeneous Poisson process."""
        return time_gaps(self.data.index) * self.intensity

    def residuals(self) -> np.ndarray:
        """``log(1 + xi (x - u) / beta) / xi``: Exp(1) if the GPD fits."""
        xi, beta = self.par_ests["xi"], self.par_ests["beta"]
        z = (self.data.to_numpy() - self.threshold) / beta
        return z if xi == 0 else np.log1p(xi * z) / xi

    def summary(self) -> str:
        lines = [f"Point-process POT fit: {self.n_exceed} exceedances of {self.threshold:g} "
                 f"over a span of {self.span:g}"
                 + (f" (declustered, run = {self.run})" if self.run is not None else ""),
                 f"{'':8s}{'estimate':>14s}{'std.err':>14s}"]
        for k in self.par_ests.index:
            se = self.par_ses.get(k, math.nan)
            lines.append(f"{k:8s}{self.par_ests[k]:14.6g}{se:14.6g}")
        lines.append(f"intensity {self.intensity:.6g}; neg. log-likelihood "
                     f"{self.nllh_final:.6f}; convergence code {self.convergence}")
        return "\n".join(lines)

    def plot(self, which: str = "points", **kwargs):
        """Draw a diagnostic plot (see :func:`evip.plot.plot_pot`); needs matplotlib.
        See :func:`evip.plot.plot_pot`."""
        from .plot import plot_pot
        return plot_pot(self, which, **kwargs)

    __str__ = summary


def _pp_nll(theta, exc, u, span):
    xi, sigma, mu = theta
    if sigma <= 0:
        return math.inf
    z = (exc - mu) / sigma
    zu = (u - mu) / sigma
    if xi == 0:
        return span * math.exp(-zu) + exc.size * math.log(sigma) + z.sum()
    if 1 + xi * zu <= 0 or (1 + xi * z).min() <= 0:
        return math.inf
    y = np.log1p(xi * z)
    return (span * math.exp(-math.log1p(xi * zu) / xi) + exc.size * math.log(sigma)
            + (1 / xi + 1) * y.sum())


def _pp_nll_legacy(theta, exc, u, span):
    t1, t2, t3 = (float(t) for t in theta)
    try:
        if t2 <= 0 or min(1 + (t1 * (e - t3)) / t2 for e in exc) <= 0:
            return 1e6
        y = [math.log(1 + (t1 * (e - t3)) / t2) for e in exc]
        term3 = (1 / t1 + 1) * math.fsum(y)
        term1 = span * math.pow(1 + (t1 * (u - t3)) / t2, -1 / t1)
        term2 = len(y) * math.log(t2)
    except (ValueError, ZeroDivisionError, OverflowError):
        return math.nan
    return term1 + term2 + term3


def pot(data, threshold: float | None = None, nextremes: int | None = None,
        run: float | None = None, *, legacy: bool = False,
        control: dict | None = None) -> POTFit:
    """Fit the point-process model for exceedances of a threshold (evir ``pot``).

    ``data`` is a Series indexed by date (time unit: days) or by numeric time;
    anything else is treated as observed at times ``0, 1, …`` (evir:
    ``times = 1:n``). Give either ``threshold`` or ``nextremes``.

    ``run`` declusters the exceedances first (:func:`decluster`): a new
    cluster starts after a gap longer than ``run`` time units, and only
    cluster maxima are fitted. As in evir, ``p_less_thresh`` is computed from
    all exceedances, before declustering.

    Differences from evir (``legacy=True`` reproduces evir's optimiser path and
    likelihood):

    * the optimum is found to high accuracy (B11);
    * ξ = 0 uses the limiting likelihood, and points where
      ``1 + xi (u - mu) / sigma <= 0`` are infeasible (evir evaluates a NaN
      there, which its optimiser treats as a large value);
    * a numeric (non-date) index is used in its own units; evir would read a
      numeric ``times`` attribute as seconds since 1970;
    * an index that is not sorted is sorted by time, with a warning (B18);
      evir takes the span from the first and last rows, whatever their times;
    * at least 4 exceedances (after declustering) are needed, 2 with
      ``legacy=True``, and a :class:`~evip.SmallSampleWarning` is given below
      15, since the likelihood is often degenerate for so few.
    """
    s = time_ordered(as_series(data), "data")
    s = s[~s.isna()]
    n = len(s)
    check_count(n, 2, "point-process fit needs observations")
    if np.isinf(s.to_numpy()).any():
        raise ValueError("data contain infinite values")
    idx = s.index
    if isinstance(idx, pd.DatetimeIndex):
        span = float((idx[-1] - idx[0]) / pd.Timedelta(days=1))
    elif isinstance(idx, pd.RangeIndex):
        s.index = pd.RangeIndex(1, n + 1)  # evir: times = 1:n
        span = float(n - 1)
    else:
        span = float(idx[-1] - idx[0])
    if not span > 0:
        raise ValueError("the observations span no time (all times are equal)")
    period = (s.index[0], s.index[-1])
    if (threshold is None) == (nextremes is None):
        raise ValueError("Enter EITHER a threshold or the number of upper extremes")
    if nextremes is not None:
        threshold = findthresh(s.to_numpy(), nextremes)
    threshold = float(threshold)
    exc_s = s[s > threshold]
    n_exceed = len(exc_s)
    minimum = 2 if legacy else MIN_EXCEEDANCES_POT
    check_count(n_exceed, minimum, "point-process fit needs exceedances",
                f" of threshold {threshold:g}")
    p_less = 1 - n_exceed / n
    if run is not None:
        exc_s = decluster(exc_s, run)
        n_exceed = len(exc_s)
        check_count(n_exceed, minimum, "point-process fit needs exceedances",
                    f" after declustering with run = {run:g}")
    if np.ptp(exc_s.to_numpy()) == 0:
        raise ValueError("all exceedances are equal; the point-process model cannot be fitted")
    if not legacy:
        warn_small(n_exceed, RELIABLE_EXCEEDANCES, "exceedances", stacklevel=3)
    intensity = n_exceed / span
    exc = exc_s.to_numpy()

    xbar = r_mean(exc) - threshold
    s2 = r_var(exc)
    shape0 = -0.5 * (((xbar * xbar) / s2) - 1)
    extra = ((len(exc) / span) ** (-shape0) - 1) / shape0
    betahat = 0.5 * xbar * (((xbar * xbar) / s2) + 1)
    scale0 = betahat / (1 + shape0 * extra)
    nll = _pp_nll_legacy if legacy else _pp_nll
    res, hess = minimize_nll(lambda th: nll(th, exc, threshold, span),
                             [shape0, scale0, 0.0], legacy=legacy, control=control)
    varcov = invert_hessian(hess) if hess is not None else np.full((3, 3), np.nan)
    xi, sigma, mu = res.par
    beta = sigma + xi * (threshold - mu)
    return POTFit(n=n, period=period, data=exc_s, span=span, threshold=threshold,
                  p_less_thresh=p_less, n_exceed=n_exceed, run=run,
                  par_ests=pd.Series([xi, sigma, mu, beta], index=["xi", "sigma", "mu", "beta"]),
                  par_ses=pd.Series(ses_from(varcov), index=["xi", "sigma", "mu"]),
                  varcov=varcov, intensity=intensity, nllh_final=res.value,
                  convergence=res.convergence, legacy=legacy)
