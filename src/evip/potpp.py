"""Peaks over thresholds as a point process (evir ``potpp.R``)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ._optim import ConvergenceMixin, minimize_nll, ses_from
from ._rcompat import r_mean, r_pow, r_sum, r_var
from ._validate import (
    MIN_EXCEEDANCES_POT,
    RELIABLE_EXCEEDANCES,
    check_count,
    warn_small,
)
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
        """Draw a diagnostic plot (:func:`evip.plot.plot_pot`); needs matplotlib."""
        from .plot import plot_pot
        return plot_pot(self, which, **kwargs)

    __str__ = summary


def _pp_nll(theta, exc, u, span):
    xi, sigma, mu = theta
    if sigma <= 0:
        return math.inf
    z = (exc - mu) / sigma
    zu = (u - mu) / sigma
    # np.exp: inf rather than OverflowError far from the data
    if xi == 0:
        return span * np.exp(-zu) + exc.size * math.log(sigma) + z.sum()
    if 1 + xi * zu <= 0 or (1 + xi * z).min() <= 0:
        return math.inf
    y = np.log1p(xi * z)
    return (span * np.exp(-math.log1p(xi * zu) / xi) + exc.size * math.log(sigma)
            + (1 / xi + 1) * y.sum())


def _pp_nll_legacy(theta, exc, u, span):
    # evir's code with R's arithmetic (libm log and pow, long-double sum)
    t1, t2, t3 = (float(t) for t in theta)
    try:
        if t2 <= 0 or min(1 + (t1 * (e - t3)) / t2 for e in exc) <= 0:
            return 1e6
        y = [math.log(1 + (t1 * (e - t3)) / t2) for e in exc]
        term3 = (1 / t1 + 1) * r_sum(y)
        term1 = span * r_pow(1 + (t1 * (u - t3)) / t2, -1 / t1)
        term2 = len(y) * math.log(t2)
    except (ValueError, ZeroDivisionError):
        return math.nan
    return term1 + term2 + term3


def pot(data, threshold: float | None = None, nextremes: int | None = None,
        run: float | None = None, *, legacy: bool = False,
        control: dict | None = None) -> POTFit:
    """Fit the point-process model for exceedances of a threshold (evir ``pot``).

    ``data`` is a Series indexed by date (time unit: days) or by numeric time;
    anything else is treated as observed at times ``1, …, n`` (evir:
    ``times = 1:n``). Give either ``threshold`` or ``nextremes``.

    ``run`` declusters the exceedances first (:func:`decluster`) and only the
    cluster maxima are fitted; ``p_less_thresh`` counts all exceedances, as in
    evir.

    By default the optimum is found accurately (B11), ξ = 0 is the limiting
    likelihood, a numeric index keeps its units, an unsorted index is sorted
    (B18) and at least 4 exceedances are needed, with a
    :class:`~evip.SmallSampleWarning` below 15. ``legacy=True`` reproduces
    evir's optimiser path and likelihood (``docs/differences.md``).
    """
    s = time_ordered(as_series(data), "data").dropna()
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
        warn_small(n_exceed, RELIABLE_EXCEEDANCES, "exceedances")
    intensity = n_exceed / span
    exc = exc_s.to_numpy()

    # starting values: moment estimates of the GPD of the excesses, mapped to
    # the point process (beta = sigma rate^-xi); evir puts the location at 0
    xbar = r_mean(exc) - threshold
    s2 = r_var(exc)
    shape0 = -0.5 * (((xbar * xbar) / s2) - 1)
    with np.errstate(all="ignore"):  # R's arithmetic: shape0 = 0 gives NaN, not an exception
        extra = float((r_pow(intensity, -shape0) - 1) / np.float64(shape0))
        betahat = 0.5 * xbar * (((xbar * xbar) / s2) + 1)
        scale0 = float(betahat / (1 + shape0 * np.float64(extra)))
    if legacy:
        nll, start = _pp_nll_legacy, [shape0, scale0, 0.0]
    else:  # B19: the location matching the observed rate, or the exponential fit if the
        # moment estimate puts exceedances outside the support (or shape0 = 0)
        nll, start = _pp_nll, [shape0, scale0, threshold - scale0 * extra]
        if not math.isfinite(_pp_nll(start, exc, threshold, span)):
            start = [0.0, xbar, threshold + xbar * math.log(intensity)]
    res, varcov = minimize_nll(lambda th: nll(th, exc, threshold, span), start,
                               legacy=legacy, control=control, scale=lambda th: (1, th[1], th[1]))
    xi, sigma, mu = res.par
    beta = sigma + xi * (threshold - mu)
    return POTFit(n=n, period=period, data=exc_s, span=span, threshold=threshold,
                  p_less_thresh=p_less, n_exceed=n_exceed, run=run,
                  par_ests=pd.Series([xi, sigma, mu, beta], index=["xi", "sigma", "mu", "beta"]),
                  par_ses=pd.Series(ses_from(varcov), index=["xi", "sigma", "mu"]),
                  varcov=varcov, intensity=intensity, nllh_final=res.value,
                  convergence=res.convergence, legacy=legacy)
