"""GEV and GPD distributions in evir's parameterisation.

* GEV(xi, mu, sigma): ``F(x) = exp(-(1 + xi (x - mu) / sigma) ** (-1 / xi))``
* GPD(xi, mu, beta):  ``F(x) = 1 - (1 + xi (x - mu) / beta) ** (-1 / xi)``

``xi > 0`` is the heavy-tailed (Fréchet / Pareto) case. Note that
``scipy.stats.genextreme`` uses ``c = -xi``, while ``scipy.stats.genpareto``
uses ``c = xi``.

By default the functions are correct for every ``xi``, including ``xi = 0``
(Gumbel and exponential limits), and respect the support: the density is 0 and
the cdf is 0 or 1 outside it. ``legacy=True`` evaluates evir's literal formulas
instead, in R's arithmetic, so that the values are R's bit for bit. These agree
inside the support for ``xi != 0`` but give NaN or meaningless values elsewhere
(see ``docs/differences.md``, B2).

All parameters broadcast against each other and against ``x``/``q``/``p``. A
non-positive scale gives NaN, silently.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

from ._rcompat import r_exp, r_log, r_pow

__all__ = ["dgev", "pgev", "qgev", "rgev", "dgpd", "pgpd", "qgpd", "rgpd"]


def _out(v):
    v = np.asarray(v, dtype=float)
    return v[()] if v.ndim == 0 else v


def _scipy(method, x, c, loc, scale):
    """A ``scipy.stats`` distribution method; degenerate parameters (scale 0,
    infinite location) give NaN without numpy's warnings."""
    with np.errstate(all="ignore"):
        return _out(method(x, np.asarray(c, dtype=float), loc=loc, scale=scale))


def _evir(formula):
    """evir's ``formula`` (written for scalars in R's arithmetic: IEEE division,
    R's ``^``, libm ``exp`` and ``log``) applied elementwise with broadcasting:
    exact, but slow."""
    vec = np.vectorize(lambda *a: formula(*map(np.float64, a)), otypes=[float])

    def apply(*args):
        with np.errstate(all="ignore"):
            return _out(vec(*args))
    return apply


@_evir
def _dgev_evir(x, xi, mu, sigma):
    tmp = 1 + (xi * (x - mu)) / sigma
    return ((tmp > 0) * (r_pow(tmp, -1 / xi - 1) * r_exp(-r_pow(tmp, -1 / xi)))) / sigma


@_evir
def _pgev_evir(q, xi, mu, sigma):
    return r_exp(-r_pow(1 + (xi * (q - mu)) / sigma, -1 / xi))


@_evir
def _qgev_evir(p, xi, mu, sigma):
    return mu + (sigma / xi) * (r_pow(-r_log(p), -xi) - 1)


@_evir
def _dgpd_evir(x, xi, mu, beta):
    return r_pow(beta, -1.0) * r_pow(1 + (xi * (x - mu)) / beta, (-1 / xi) - 1)


@_evir
def _pgpd_evir(q, xi, mu, beta):
    return 1 - r_pow(1 + (xi * (q - mu)) / beta, -1 / xi)


@_evir
def _qgpd_evir(p, xi, mu, beta):
    return mu + (beta / xi) * (r_pow(1 - p, -xi) - 1)


# --------------------------------------------------------------------- GEV
def dgev(x, xi=1.0, mu=0.0, sigma=1.0, *, legacy: bool = False):
    """GEV density (evir ``dgev``)."""
    if legacy:
        return _dgev_evir(x, xi, mu, sigma)
    return _scipy(stats.genextreme.pdf, x, -np.asarray(xi, dtype=float), mu, sigma)


def pgev(q, xi=1.0, mu=0.0, sigma=1.0, *, legacy: bool = False):
    """GEV distribution function (evir ``pgev``)."""
    if legacy:
        return _pgev_evir(q, xi, mu, sigma)
    return _scipy(stats.genextreme.cdf, q, -np.asarray(xi, dtype=float), mu, sigma)


def qgev(p, xi=1.0, mu=0.0, sigma=1.0, *, legacy: bool = False):
    """GEV quantile function (evir ``qgev``)."""
    if legacy:
        return _qgev_evir(p, xi, mu, sigma)
    return _scipy(stats.genextreme.ppf, p, -np.asarray(xi, dtype=float), mu, sigma)


def rgev(n: int, xi=1.0, mu=0.0, sigma=1.0, *, random_state=None) -> np.ndarray:
    """Random GEV variates by inversion, as in evir (``qgev(U)``)."""
    u = np.random.default_rng(random_state).uniform(size=n)
    return qgev(u, xi, mu, sigma)


# --------------------------------------------------------------------- GPD
def dgpd(x, xi, mu=0.0, beta=1.0, *, legacy: bool = False):
    """GPD density (evir ``dgpd``)."""
    if legacy:
        return _dgpd_evir(x, xi, mu, beta)
    return _scipy(stats.genpareto.pdf, x, xi, mu, beta)


def pgpd(q, xi, mu=0.0, beta=1.0, *, legacy: bool = False):
    """GPD distribution function (evir ``pgpd``)."""
    if legacy:
        return _pgpd_evir(q, xi, mu, beta)
    return _scipy(stats.genpareto.cdf, q, xi, mu, beta)


def qgpd(p, xi, mu=0.0, beta=1.0, *, legacy: bool = False):
    """GPD quantile function (evir ``qgpd``)."""
    if legacy:
        return _qgpd_evir(p, xi, mu, beta)
    return _scipy(stats.genpareto.ppf, p, xi, mu, beta)


def rgpd(n: int, xi, mu=0.0, beta=1.0, *, random_state=None) -> np.ndarray:
    """Random GPD variates by inversion, as in evir (``qgpd(U)``)."""
    u = np.random.default_rng(random_state).uniform(size=n)
    return qgpd(u, xi, mu, beta)
