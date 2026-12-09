"""Confidence intervals: shape, quant, gpd_q, gpd_sfall and rlevel_gev against R
(fixtures/phase4.json) and against independent calculations for the default
behaviour; the profile_ci helper on a profile with known endpoints."""

import dataclasses
import math

import numpy as np
import pytest
from conftest import num, scalar
from scipy import optimize, stats

from evip import load_dataset
from evip._profile import Profile, profile_ci
from evip.bmax import _gev_nll, gev, rlevel_gev
from evip.tails import _gpd_nll, gpd, gpd_q, gpd_sfall, quant, riskmeasures, shape

DATA = {"danish": lambda: load_dataset("danish"), "-bmw": lambda: -load_dataset("bmw"),
        "nidd.thresh": lambda: load_dataset("nidd.thresh"),
        "nidd.annual": lambda: load_dataset("nidd.annual"),
        "-siemens": lambda: -load_dataset("siemens")}


def _opt(v):
    x = scalar(v)
    return None if np.isnan(x) else x


def _gpdq_fit(c, legacy=True):
    ne = _opt(c["nextremes_arg"])
    return gpd(DATA[c["data"]](), threshold=_opt(c["threshold_arg"]),
               nextremes=None if ne is None else int(ne), legacy=legacy)


# ------------------------------------------------------------- legacy == R
def test_shape_legacy(fixture):
    for c in fixture("phase4")["shape"]:
        kw = {k: int(scalar(c[k])) for k in ("models", "start", "end")}
        out = shape(DATA[c["data"]](), legacy=True, **kw)
        np.testing.assert_array_equal(out["exceedances"], num(c["exceedances"]))
        np.testing.assert_array_equal(out["threshold"], num(c["threshold"]))
        np.testing.assert_array_equal(out["shape"], num(c["shape"]))
        np.testing.assert_array_equal(out["se"], num(c["se"]))


def test_quant_legacy(fixture):
    for c in fixture("phase4")["quant"]:
        kw = {k: int(scalar(c[k])) for k in ("models", "start", "end")}
        out = quant(DATA[c["data"]](), p=scalar(c["p"]), legacy=True, **kw)
        np.testing.assert_array_equal(out["threshold"], num(c["threshold"]))
        np.testing.assert_array_equal(out["qest"], num(c["qest"]))
        for col in ("lower", "upper"):  # scipy's normal quantile is not R's qnorm
            np.testing.assert_allclose(out[col], num(c[col]), rtol=1e-14)


def test_gpd_q_sfall_legacy(fixture):
    for c in fixture("phase4")["gpdq"]:
        f = _gpdq_fit(c)
        p = scalar(c["p"])
        assert max(f.data) * 1.5 == scalar(c["plotmax"])
        cases = [("q_lik", gpd_q(f, p, legacy=True)),
                 ("q_lik99", gpd_q(f, p, ci_p=0.99, like_num=80, legacy=True)),
                 ("q_eplot", gpd_q(f, 0.99, tail=False, legacy=True)),
                 ("sfall", gpd_sfall(f, p, legacy=True))]
        for key, res in cases:  # grid + spline: identical to R
            np.testing.assert_array_equal(res.as_series().to_numpy(), num(c[key]),
                                          err_msg=f"{c['data']} {key}")
        wald = gpd_q(f, p, ci_type="wald", legacy=True)
        np.testing.assert_allclose(wald.as_series().to_numpy(), num(c["q_wald"]), rtol=1e-14)


def test_rlevel_legacy(fixture):
    for c in fixture("phase4")["rlevel"]:
        b = c["block"]
        block = b if isinstance(b, str) else _opt(b)
        block = None if block is None else (block if isinstance(block, str) else int(block))
        f = gev(DATA[c["data"]](), block=block, legacy=True)
        assert f.nllh_final == scalar(c["nllh_final"])
        res = rlevel_gev(f, scalar(c["k_blocks"]), legacy=True)
        np.testing.assert_array_equal(list(res), num(c["rlevel"]))


# ------------------------------------------------- fixed behaviour, checked
def _brute_profile(nll_of_nuisance, starts):
    best = math.inf
    for x0 in starts:
        with np.errstate(invalid="ignore"):  # inf - inf where the simplex is infeasible
            r = optimize.minimize(nll_of_nuisance, x0, method="Nelder-Mead",
                                  options=dict(xatol=1e-11, fatol=1e-12, maxiter=40000))
        best = min(best, r.fun)
    return -best


def test_gpd_q_endpoints_are_exact():
    f = gpd(load_dataset("danish"), threshold=10)
    excess = f.data - f.threshold
    lam = 1 / (1 - f.p_less_thresh)
    for p, conf in ((0.999, 0.95), (0.99, 0.99)):
        res = gpd_q(f, p, ci_p=conf)
        a = lam * (1 - p)
        cut = -f.nllh_final - stats.chi2.ppf(conf, 1) / 2
        for z in (res.lower, res.upper):
            def nll(t, z=z):
                g = (a ** (-t[0]) - 1) / t[0]
                return _gpd_nll((t[0], (z - f.threshold) / g), excess) if g > 0 else math.inf
            lp = _brute_profile(nll, [[0.5], [0.2], [0.9], [0.05]])
            assert lp == pytest.approx(cut, abs=1e-6)
        assert res.lower < res.estimate < res.upper


def test_gpd_sfall_not_truncated_at_plot_edge():
    f = gpd(load_dataset("danish"), threshold=10)
    legacy = gpd_sfall(gpd(load_dataset("danish"), threshold=10, legacy=True), 0.999, legacy=True)
    assert legacy.upper == pytest.approx(max(f.data) * 1.5, rel=0.01)  # evir: stuck at plotmax
    res = gpd_sfall(f, 0.999)
    assert res.upper > 2 * legacy.upper  # B6: the real interval is much wider
    excess = f.data - f.threshold
    a = (1 / (1 - f.p_less_thresh)) * 0.001
    cut = -f.nllh_final - stats.chi2.ppf(0.95, 1) / 2

    def nll(t):
        if t[0] >= 1:
            return math.inf
        g1 = (a ** (-t[0]) - 1) / t[0] + 1
        return _gpd_nll((t[0], (1 - t[0]) * (res.upper - f.threshold) / g1), excess)
    assert _brute_profile(nll, [[0.5], [0.7], [0.9], [0.3]]) == pytest.approx(cut, abs=1e-6)
    with pytest.raises(ValueError, match="infinite"):
        gpd_sfall(dataclasses.replace(f, par_ests=f.par_ests * [2.4, 1]), 0.99)  # xi > 1


def test_wald_is_correct_delta_method():
    f = gpd(load_dataset("danish"), threshold=10)
    lam = 1 / (1 - f.p_less_thresh)
    for p in (0.99, 0.999):
        a = lam * (1 - p)

        def q(th, a=a):
            return f.threshold + th[1] * (a ** (-th[0]) - 1) / th[0]

        th0, eps = f.par_ests.to_numpy(), 1e-6
        grad = np.array([(q(th0 + d) - q(th0 - d)) / (2 * eps) for d in np.eye(2) * eps])
        se = math.sqrt(grad @ f.varcov @ grad)
        res = gpd_q(f, p, ci_type="wald")
        assert res.se == pytest.approx(se, rel=1e-7)
        legacy = gpd_q(f, p, ci_type="wald", legacy=True)
        assert legacy.se > res.se  # evir's B1 inflates it here
    # danish, p = 0.999: about 32% too wide (checked against R in PORT_PLAN)
    assert legacy.se / res.se == pytest.approx(1.32, abs=0.03)


def test_quant_fixed_matches_gpd_q_wald():
    x = load_dataset("danish")
    tab = quant(x, p=0.999, models=8, start=40, end=400)
    for _, row in tab.iterrows():
        f = gpd(x, nextremes=int(row["exceedances"]), information="expected")
        r = gpd_q(f, 0.999, ci_type="wald")
        assert (row["qest"], row["se"]) == (r.estimate, r.se)


def test_quant_uses_actual_exceedances():
    x = load_dataset("danish")
    tab = quant(x, p=0.999, models=30, start=15, end=500)
    fits = [gpd(x, nextremes=int(k), information="expected") for k in tab["exceedances"]]
    tied = [i for i, f in enumerate(fits) if f.n_exceed != tab["exceedances"][i]]
    assert tied, "danish has ties at some of these thresholds"
    leg = quant(x, p=0.999, models=30, start=15, end=500, legacy=True)
    i = tied[0]
    assert tab["qest"][i] != pytest.approx(leg["qest"][i], rel=1e-6)  # B14 changes them


def test_shape_fixed_close_to_legacy():
    x = load_dataset("danish")
    a, b = shape(x, models=10), shape(x, models=10, legacy=True)
    np.testing.assert_allclose(a["shape"], b["shape"], atol=5e-3)


def test_rlevel_fixed_endpoints_and_b7():
    x = load_dataset("nidd.annual")
    f = gev(x)
    res = rlevel_gev(f, 100)
    legacy = rlevel_gev(gev(x, legacy=True), 100, legacy=True)
    xi, s, _ = f.par_ests
    yp = -math.log(1 - 0.01)
    cut = -f.nllh_final - stats.chi2.ppf(0.95, 1) / 2
    for z in (res.lower, res.upper):
        def nll(t, z=z):  # the location given by the return level z
            mu = z - t[1] * (yp ** (-t[0]) - 1) / t[0]
            return _gev_nll((t[0], t[1], mu), x.to_numpy()) if t[1] > 0 else math.inf

        lp = _brute_profile(nll, [[xi, s], [0.1, 30], [0.5, 40], [0.8, 50], [1.0, 60]])
        assert lp == pytest.approx(cut, abs=1e-5)
    # evir's upper limit (816) is far inside the real interval (B7)
    assert legacy.upper == pytest.approx(815.93, abs=0.01)
    assert res.upper > 1900


def test_rlevel_negative_levels_work():
    x = load_dataset("bmw")  # gains: return levels are positive, but test a shift
    f = gev(x - 1.0, block="semester")
    res = rlevel_gev(f, 20)
    assert res.lower < res.estimate < res.upper < 0


def test_ci_result_unpacking():
    f = gpd(load_dataset("danish"), threshold=10)
    lo, est, hi = gpd_q(f, 0.99)
    assert lo < est < hi
    wald = gpd_q(f, 0.99, ci_type="wald").as_series()
    assert list(wald.index) == ["lower", "estimate", "se", "upper"]


# ------------------------------------------------------- profile_ci helper
def _quadratic_profile(est, s):
    # lp(z) = -(z - est)^2 / (2 s^2) after minimising over the nuisance parameter
    def nll_given(z):
        return lambda th: (z - est) ** 2 / (2 * s ** 2) + (th[0] - 1.0) ** 2
    return Profile(nll_given, [0.0])


@pytest.mark.parametrize("conf", [0.9, 0.95, 0.99])
def test_profile_ci_finds_the_exact_endpoints(conf):
    est, s = 3.0, 0.7
    half = s * math.sqrt(stats.chi2.ppf(conf, 1))
    res = profile_ci(_quadratic_profile(est, s), est, 0.0, conf, s, fallback_step=1.0)
    assert res.lower == pytest.approx(est - half, rel=1e-11)
    assert res.upper == pytest.approx(est + half, rel=1e-11)
    assert res.method == "likelihood" and res.estimate == est and res.max_loglik == 0.0


def test_profile_ci_respects_the_lower_limit_and_records_display_points():
    est, s = 1.0, 0.7
    res = profile_ci(_quadratic_profile(est, s), est, 0.0, 0.95, s, fallback_step=1.0,
                     lower_limit=0.5, display_points=[0.9, 1.1, 2.5])
    assert res.lower == 0.5                      # the profile is still above the cut-off there
    assert {0.9, 1.1, 2.5} <= set(res.profile["x"])


@pytest.mark.parametrize("se", [math.nan, math.inf, 0.0, -1.0])
def test_profile_ci_brackets_with_the_fallback_step_when_the_se_is_unusable(se):
    est, s = 3.0, 0.7
    half = s * math.sqrt(stats.chi2.ppf(0.95, 1))
    res = profile_ci(_quadratic_profile(est, s), est, 0.0, 0.95, se, fallback_step=0.05)
    assert (res.lower, res.upper) == pytest.approx((est - half, est + half), rel=1e-11)


def test_profile_ci_warns_about_profile_points_that_did_not_converge(monkeypatch):
    from evip import _profile
    real = _profile.nmmin_restarted
    monkeypatch.setattr(_profile, "nmmin_restarted",
                        lambda *a, **k: dataclasses.replace(real(*a, **k), convergence=1))
    with pytest.warns(RuntimeWarning, match="did not converge at"):
        profile_ci(_quadratic_profile(3.0, 0.7), 3.0, 0.0, 0.95, 0.7, fallback_step=0.05)


@pytest.mark.parametrize("unit", [1e-9, 1e6])
def test_b20_intervals_do_not_depend_on_units(unit):
    x = load_dataset("danish")
    ref = gpd_q(gpd(x, threshold=10), 0.999)
    got = gpd_q(gpd(x * unit, threshold=10 * unit), 0.999)
    # the estimate is as precise as the fitted parameters; the endpoints are
    # solved on the profile likelihood
    assert got.estimate / unit == pytest.approx(ref.estimate, rel=1e-6)
    assert (got.lower / unit, got.upper / unit) == pytest.approx((ref.lower, ref.upper), rel=1e-8)


def test_tail_quantiles_must_lie_above_the_threshold():
    x = load_dataset("danish")
    fit = gpd(x, threshold=10)
    for kw in ({}, {"ci_type": "wald"}):
        with pytest.raises(ValueError, match="p_less_thresh"):
            gpd_q(fit, 0.5, **kw)
    with pytest.raises(ValueError, match="p_less_thresh"):
        gpd_sfall(fit, fit.p_less_thresh)
    assert gpd_q(fit, 0.5, tail=False).lower > 10  # the excess distribution
    old = gpd(x, threshold=10, legacy=True)  # evir extrapolates below the threshold
    assert gpd_q(old, 0.5, ci_type="wald", legacy=True).estimate < 10


def test_tail_functions_need_a_gpd_tail_fit():
    block_fit = gev(load_dataset("nidd.annual"))
    for f in (riskmeasures, gpd_q, gpd_sfall):
        with pytest.raises(TypeError, match="GPD tail fit"):
            f(block_fit, 0.99)


def test_rlevel_legacy_at_xi_zero_is_the_gumbel_quantile():
    fit = gev(load_dataset("nidd.annual"), legacy=True)
    fit.par_ests["xi"] = 0.0  # evir's qgev switches formula; no division by 0
    mu, sigma = fit.par_ests["mu"], fit.par_ests["sigma"]
    assert rlevel_gev(fit, 20, legacy=True).estimate == mu - sigma * math.log(-math.log(0.95))


def test_legacy_wald_fails_where_evir_divides_by_a_zero_threshold():
    fit = gpd(load_dataset("danish") - 5, threshold=0.0, legacy=True)
    with pytest.raises(ValueError, match="divides by the threshold"):
        gpd_q(fit, 0.99, ci_type="wald", legacy=True)
    assert math.isfinite(gpd_q(fit, 0.99, ci_type="wald").upper)
