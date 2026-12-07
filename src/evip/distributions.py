"""GEV and GPD distributions in evir's parameterisation.

* GEV(xi, mu, sigma): ``F(x) = exp(-(1 + xi (x - mu) / sigma) ** (-1 / xi))``
* GPD(xi, mu, beta):  ``F(x) = 1 - (1 + xi (x - mu) / beta) ** (-1 / xi)``

``xi > 0`` is the heavy-tailed (Fréchet / Pareto) case. Note that
``scipy.stats.genextreme`` uses ``c = -xi``, while ``scipy.stats.genpareto``
uses ``c = xi``.

By default the functions are correct for every ``xi``, including ``xi = 0``
(Gumbel and exponential limits), and respect the support: the density is 0 and
the cdf is 0 or 1 outside it. ``legacy=True`` evaluates evir's literal formulas
instead. These agree inside the support for ``xi != 0`` but give NaN or
meaningless values elsewhere (see ``docs/differences.md``, B2).

All parameters broadcast against each other and against ``x``/``q``/``p``. A
non-positive scale gives NaN.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

__all__ = ["dgev", "pgev", "qgev", "rgev", "dgpd", "pgpd", "qgpd", "rgpd"]


def _out(v):
    v = np.asarray(v, dtype=float)
    return v[()] if v.ndim == 0 else v


def _rpow(x, y):
    """``x ** y`` with R's ``R_pow`` rule for a zero base: ``0 ** -k = +Inf``
    whatever the sign of the zero (IEEE/numpy give ``-Inf`` for ``-0.0``)."""
    return (x + 0.0) ** y  # -0.0 + 0.0 == +0.0


def _rng(random_state):
    return np.random.default_rng(random_state)


# --------------------------------------------------------------------- GEV
def dgev(x, xi=1.0, mu=0.0, sigma=1.0, *, legacy: bool = False):
    """GEV density (evir ``dgev``)."""
    if legacy:
        x, xi, mu, sigma = (np.asarray(a, dtype=float) for a in (x, xi, mu, sigma))
        with np.errstate(all="ignore"):
            tmp = 1 + (xi * (x - mu)) / sigma
            return _out(((tmp > 0) * (_rpow(tmp, -1 / xi - 1) * np.exp(-_rpow(tmp, -1 / xi)))) / sigma)
    return _out(stats.genextreme.pdf(x, -np.asarray(xi, dtype=float), loc=mu, scale=sigma))


def pgev(q, xi=1.0, mu=0.0, sigma=1.0, *, legacy: bool = False):
    """GEV distribution function (evir ``pgev``)."""
    if legacy:
        q, xi, mu, sigma = (np.asarray(a, dtype=float) for a in (q, xi, mu, sigma))
        with np.errstate(all="ignore"):
            return _out(np.exp(-_rpow(1 + (xi * (q - mu)) / sigma, -1 / xi)))
    return _out(stats.genextreme.cdf(q, -np.asarray(xi, dtype=float), loc=mu, scale=sigma))


def qgev(p, xi=1.0, mu=0.0, sigma=1.0, *, legacy: bool = False):
    """GEV quantile function (evir ``qgev``)."""
    p, xi, mu, sigma = (np.asarray(a, dtype=float) for a in (p, xi, mu, sigma))
    if legacy:
        with np.errstate(all="ignore"):
            return _out(mu + (sigma / xi) * (_rpow(-np.log(p), -xi) - 1))
    return _out(stats.genextreme.ppf(p, -xi, loc=mu, scale=sigma))


def rgev(n: int, xi=1.0, mu=0.0, sigma=1.0, *, random_state=None):
    """Random GEV variates by inversion, as in evir (``qgev(U)``)."""
    u = _rng(random_state).uniform(size=n)
    return qgev(u, xi, mu, sigma)


# --------------------------------------------------------------------- GPD
def dgpd(x, xi, mu=0.0, beta=1.0, *, legacy: bool = False):
    """GPD density (evir ``dgpd``)."""
    if legacy:
        x, xi, mu, beta = (np.asarray(a, dtype=float) for a in (x, xi, mu, beta))
        with np.errstate(all="ignore"):
            return _out(_rpow(beta, -1.0) * _rpow(1 + (xi * (x - mu)) / beta, (-1 / xi) - 1))
    return _out(stats.genpareto.pdf(x, np.asarray(xi, dtype=float), loc=mu, scale=beta))


def pgpd(q, xi, mu=0.0, beta=1.0, *, legacy: bool = False):
    """GPD distribution function (evir ``pgpd``)."""
    if legacy:
        q, xi, mu, beta = (np.asarray(a, dtype=float) for a in (q, xi, mu, beta))
        with np.errstate(all="ignore"):
            return _out(1 - _rpow(1 + (xi * (q - mu)) / beta, -1 / xi))
    return _out(stats.genpareto.cdf(q, np.asarray(xi, dtype=float), loc=mu, scale=beta))


def qgpd(p, xi, mu=0.0, beta=1.0, *, legacy: bool = False):
    """GPD quantile function (evir ``qgpd``)."""
    p, xi, mu, beta = (np.asarray(a, dtype=float) for a in (p, xi, mu, beta))
    if legacy:
        with np.errstate(all="ignore"):
            return _out(mu + (beta / xi) * (_rpow(1 - p, -xi) - 1))
    return _out(stats.genpareto.ppf(p, xi, loc=mu, scale=beta))


def rgpd(n: int, xi, mu=0.0, beta=1.0, *, random_state=None):
    """Random GPD variates by inversion, as in evir (``qgpd(U)``)."""
    u = _rng(random_state).uniform(size=n)
    return qgpd(u, xi, mu, beta)
