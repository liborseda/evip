import numpy as np
import pytest
from conftest import num, scalar
from scipy import integrate

from evip.distributions import dgev, dgpd, pgev, pgpd, qgev, qgpd, rgev, rgpd

FUNCS = {"dgev": dgev, "pgev": pgev, "qgev": qgev, "dgpd": dgpd, "pgpd": pgpd, "qgpd": qgpd}


def _cases(fixture):
    return fixture("distributions")["cases"]


def test_legacy_reproduces_r_exactly(fixture):
    """legacy=True evaluates evir's literal formulas in R's arithmetic: the same
    values, NaNs and Infs, bit for bit."""
    for c in _cases(fixture):
        xi, loc, sc = scalar(c["xi"]), scalar(c["loc"]), scalar(c["scale"])
        for name, f in FUNCS.items():
            arg = num(c["p"] if name.startswith("q") else c["x"])
            np.testing.assert_array_equal(f(arg, xi, loc, sc, legacy=True), num(c[name]),
                                          err_msg=f"{name} xi={xi}")


def test_legacy_follows_r_pow_at_infinity():
    # R: x <- c(-Inf, Inf); pgev(x, 0.3); dgev(x, -0.3); pgpd(x, -0.3); dgpd(x, 0.3)
    # (R's ^ gives NaN for (-Inf)^non-integer and negative^Inf; C's pow does not)
    x, nan, inf = np.array([-np.inf, np.inf]), np.nan, np.inf
    np.testing.assert_array_equal(pgev(x, 0.3, legacy=True), [nan, 1])
    np.testing.assert_array_equal(dgev(x, -0.3, legacy=True), [nan, nan])
    np.testing.assert_array_equal(pgpd(x, -0.3, legacy=True), [-inf, nan])
    np.testing.assert_array_equal(dgpd(x, 0.3, legacy=True), [nan, 0])


def _gev_support(x, xi, mu, s):
    t = 1 + xi * (x - mu) / s
    return t > 1e-12 if xi != 0 else np.ones_like(x, dtype=bool)


def _gpd_support(x, xi, mu, b):
    ok = x >= mu
    if xi < 0:
        ok &= x < mu - b / xi
    return ok


def test_default_matches_r_inside_support(fixture):
    for c in _cases(fixture):
        xi, loc, sc = scalar(c["xi"]), scalar(c["loc"]), scalar(c["scale"])
        if xi == 0:
            continue  # evir has no xi = 0 case
        x, p = num(c["x"]), num(c["p"])
        # evir's closed forms lose a few digits through cancellation (e.g. tiny p
        # or |xi| near 0); scipy is the more accurate side here.
        tol = (dict(rtol=1e-6, atol=1e-12) if abs(xi) < 1e-3 else dict(rtol=1e-10, atol=1e-14))
        m = _gev_support(x, xi, loc, sc)
        for name in ("dgev", "pgev"):
            np.testing.assert_allclose(FUNCS[name](x[m], xi, loc, sc), num(c[name])[m], **tol)
        m = _gpd_support(x, xi, loc, sc) & (x > loc)
        for name in ("dgpd", "pgpd"):
            np.testing.assert_allclose(FUNCS[name](x[m], xi, loc, sc), num(c[name])[m], **tol)
        inner = (p > 0) & (p < 1)
        for name in ("qgev", "qgpd"):
            np.testing.assert_allclose(FUNCS[name](p[inner], xi, loc, sc), num(c[name])[inner],
                                       **tol)


def test_xi_zero_limits():
    x = np.linspace(-3, 8, 23)
    tight = dict(rtol=1e-14)
    np.testing.assert_allclose(pgev(x, 0.0), np.exp(-np.exp(-x)), **tight)
    np.testing.assert_allclose(dgev(x, 0.0), np.exp(-x - np.exp(-x)), **tight)
    xp = x[x >= 0]
    np.testing.assert_allclose(pgpd(xp, 0.0), 1 - np.exp(-xp), **tight)
    np.testing.assert_allclose(dgpd(xp, 0.0), np.exp(-xp), **tight)
    p = np.array([0.01, 0.5, 0.99])
    np.testing.assert_allclose(qgev(p, 0.0, 1.0, 2.0), 1 - 2 * np.log(-np.log(p)), **tight)
    np.testing.assert_allclose(qgpd(p, 0.0, 1.0, 2.0), 1 - 2 * np.log1p(-p), **tight)
    # continuity in xi: the change is O(xi), 9e-8 relative at x = -3
    np.testing.assert_allclose(pgev(x, 1e-9), pgev(x, 0.0), rtol=1e-7)


def test_support_outside():
    assert dgpd(-1.0, 0.5) == 0 and pgpd(-1.0, 0.5) == 0
    assert dgpd(3.0, -0.5) == 0 and pgpd(3.0, -0.5) == 1  # upper endpoint 2
    assert dgev(-5.0, 0.5) == 0 and pgev(-5.0, 0.5) == 0  # lower endpoint -2
    assert dgev(5.0, -0.5) == 0 and pgev(5.0, -0.5) == 1  # upper endpoint 2
    assert qgpd(1.0, -0.5) == 2.0 and qgev(0.0, 0.5) == -2.0


@pytest.mark.parametrize("xi", [-0.4, 0.0, 0.3, 1.2])
def test_density_integrates_and_quantile_inverts(xi):
    for d, p, q, kw in ((dgev, pgev, qgev, dict(mu=1.0, sigma=2.0)),
                        (dgpd, pgpd, qgpd, dict(mu=1.0, beta=2.0))):
        lo, hi = q(0.001, xi, **kw), q(0.99, xi, **kw)
        total, _ = integrate.quad(lambda t: d(t, xi, **kw), lo, hi, limit=200)
        assert total == pytest.approx(0.989, abs=1e-8)
        pp = np.array([0.001, 0.1, 0.5, 0.9, 0.999])
        np.testing.assert_allclose(p(q(pp, xi, **kw), xi, **kw), pp, rtol=1e-12)


def test_broadcasting_and_scalars():
    assert np.ndim(pgev(1.0, 0.2)) == 0
    assert pgev(np.zeros((2, 3)), np.array([0.1, 0.2, 0.3])).shape == (2, 3)
    assert np.isnan(pgpd(1.0, 0.2, beta=-1.0))
    for f in FUNCS.values():  # NaN, without scipy's numpy warnings
        assert np.isnan(f(0.5, 0.2, 0.0, 0.0))


@pytest.mark.parametrize("xi", [-0.3, 0.0, 0.4])
def test_random_variates(xi):
    from scipy import stats
    x = rgev(4000, xi, 1.0, 2.0, random_state=1)
    assert stats.kstest(x, lambda t: pgev(t, xi, 1.0, 2.0)).pvalue > 1e-3
    y = rgpd(4000, xi, 1.0, 2.0, random_state=2)
    assert stats.kstest(y, lambda t: pgpd(t, xi, 1.0, 2.0)).pvalue > 1e-3
    np.testing.assert_array_equal(rgev(5, xi, random_state=7), rgev(5, xi, random_state=7))
