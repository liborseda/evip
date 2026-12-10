"""GPD / GEV / Gumbel fits against R's evir (tests/reference/fixtures/fits.json).

* legacy=True must follow R's optimiser path: R's estimates and log-likelihood
  bit for bit, standard errors to 1e-14 (R and numpy invert the Hessian with
  different LAPACKs).
* the default mode must reach the optimum: compared with R run at
  reltol = 1e-14 (the likelihood is flat to ~1e-12 there, so estimates agree
  to ~1e-6; standard errors differ by the Hessian step, B15).
"""

import dataclasses
import warnings

import numpy as np
import pandas as pd
import pytest
from conftest import corr, num, scalar

from evip import block_maxima, load_dataset
from evip.bmax import gev, gumbel
from evip.tails import gpd, riskmeasures

EXACT = dict(par_rtol=0, se_rtol=1e-14, nll_atol=0)
TIGHT = dict(par_rtol=1e-5, se_rtol=1e-4, nll_atol=1e-9)


def _gpd_data(case):
    if "values" in case:
        return num(case["values"])
    return {"danish": load_dataset("danish"), "nidd.thresh": load_dataset("nidd.thresh"),
            "-bmw": -load_dataset("bmw")}[case["data"]]


def _gpd_kw(case):
    u, ne = scalar(case["threshold_arg"]), scalar(case["nextremes_arg"])
    return dict(threshold=None if np.isnan(u) else u,
                nextremes=None if np.isnan(ne) else int(ne))


def _gpd_cases(fixture):
    return [pytest.param(c, id=c["name"]) for c in fixture("fits")["gpd"]]


def _r_step_ok(fit):
    # R's absolute Hessian step (1e-3) is only accurate for parameters well
    # above it; elsewhere evip's default SEs deliberately differ (B15).
    return bool(np.all(np.abs(fit.par_ests.to_numpy()) > 0.3))


def _check_fit(fit, ref, *, par_rtol, se_rtol, nll_atol):
    np.testing.assert_allclose(fit.par_ests.to_numpy(), num(ref["par_ests"]), rtol=par_rtol)
    if not fit.legacy and not _r_step_ok(fit):
        se_rtol = None
    if se_rtol is None:
        if ref.get("nllh_final") is not None and not np.isnan(scalar(ref["nllh_final"])):
            assert fit.nllh_final == pytest.approx(scalar(ref["nllh_final"]), abs=nll_atol)
        return
    np.testing.assert_allclose(fit.par_ses.to_numpy(), num(ref["par_ses"]), rtol=se_rtol)
    # Off-diagonal covariances can be near zero, so compare the correlation
    # matrix with an absolute tolerance (the diagonal is covered by par_ses).
    vc_ref = num(ref["varcov"]).reshape(fit.varcov.shape, order="F")
    np.testing.assert_allclose(corr(fit.varcov), corr(vc_ref), rtol=0, atol=se_rtol * 10)
    if ref.get("nllh_final") is not None and not np.isnan(scalar(ref["nllh_final"])):
        assert fit.nllh_final == pytest.approx(scalar(ref["nllh_final"]), abs=nll_atol)


def test_gpd(fixture):
    for case in fixture("fits")["gpd"]:
        x, kw = _gpd_data(case), _gpd_kw(case)
        ref = case["ml_observed"]
        fit = gpd(x, legacy=True, **kw)
        assert fit.threshold == scalar(ref["threshold"])
        assert fit.n_exceed == int(scalar(ref["n_exceed"]))
        assert fit.p_less_thresh == scalar(ref["p_less_thresh"])
        _check_fit(fit, ref, **EXACT)
        assert fit.convergence == int(scalar(ref["converged"]))

        _check_fit(gpd(x, information="expected", legacy=True, **kw), case["ml_expected"],
                   **EXACT)
        for leg in (True, False):  # PWM is closed form: identical in both modes
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                pwm = gpd(x, method="pwm", legacy=leg, **kw)
            _check_fit(pwm, case["pwm"], **EXACT)
            # as evir: a warning and NaN standard errors for xi > 0.5
            assert len(w) == (pwm.par_ests["xi"] > 0.5) == pwm.par_ses.isna().all()

        ref = case["ml_observed_tight"]
        fit = gpd(x, **kw)
        _check_fit(fit, ref, **TIGHT)
        # default is at least as good an optimum as R's default run
        assert fit.nllh_final <= scalar(case["ml_observed"]["nllh_final"]) + 1e-9


def _gev_data(name):
    s = {"nidd.annual": load_dataset("nidd.annual"), "bmw": load_dataset("bmw"),
         "danish": load_dataset("danish"), "-bmw": -load_dataset("bmw"),
         "-spto87": -load_dataset("spto87"), "-siemens": -load_dataset("siemens")}
    return s[name]


def _block(case):
    b = case["block"]
    if isinstance(b, str):
        return b
    v = scalar(b)
    return None if np.isnan(v) else int(v)


@pytest.mark.filterwarnings("ignore:final group contains only")
def test_gev_and_gumbel(fixture):
    for case in fixture("fits")["gev"]:
        x, block = _gev_data(case["data"]), _block(case)
        ref = case["default"]
        fit = gev(x, block=block, legacy=True)
        np.testing.assert_array_equal(fit.data, num(ref["maxima"]))  # same blocks, same order
        assert fit.n == int(scalar(ref["n"]))
        _check_fit(fit, ref, **EXACT)

        fit = gev(x, block=block)
        np.testing.assert_array_equal(np.sort(fit.data), np.sort(num(ref["maxima"])))
        _check_fit(fit, case["tight"], **TIGHT)
        assert fit.nllh_final <= scalar(ref["nllh_final"]) + 1e-9

        if "gumbel" in case:
            g = gumbel(x, block=block, legacy=True)
            np.testing.assert_array_equal(g.data, num(case["gumbel"]["maxima"]))
            _check_fit(g, case["gumbel"], **EXACT)
            _check_fit(gumbel(x, block=block), case["gumbel_tight"], **TIGHT)


def test_calendar_blocks_chronological():
    danish = load_dataset("danish")
    fit = gev(danish, block="month")
    months = danish.groupby(danish.index.to_period("M")).max()
    np.testing.assert_array_equal(fit.data, months.to_numpy())  # chronological
    legacy = gev(danish, block="month", legacy=True)
    assert not np.array_equal(legacy.data, fit.data)  # evir's string order


def test_partial_block_warning():
    x = load_dataset("nidd.thresh")  # 154 obs
    with pytest.warns(UserWarning, match="final group contains only 4"):
        gev(x, block=10)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        gev(x, block=10, legacy=True)  # evir's gev is silent
        gev(x, block=7)  # 22 even blocks: no partial-block or small-sample warning


def test_riskmeasures(fixture):
    ref = fixture("fits")["riskmeasures"]
    fit = gpd(load_dataset("danish"), threshold=10, legacy=True)
    rm = riskmeasures(fit, num(ref["p"]))
    assert list(rm.columns) == ["p", "quantile", "sfall"]
    np.testing.assert_allclose(rm["quantile"], num(ref["quantile"]), rtol=1e-15)
    np.testing.assert_allclose(rm["sfall"], num(ref["sfall"]), rtol=1e-15)


def test_riskmeasures_edge_cases():
    fit = gpd(load_dataset("danish"), threshold=10)
    exp_fit = dataclasses.replace(fit, par_ests=pd.Series([0.0, 5.0], index=["xi", "beta"]))
    rm = riskmeasures(exp_fit, [0.99])
    lam = 1 / (1 - fit.p_less_thresh)
    assert rm["quantile"][0] == pytest.approx(10 - 5 * np.log(lam * 0.01), rel=1e-15)
    assert rm["sfall"][0] == pytest.approx(rm["quantile"][0] + 5, rel=1e-15)  # ES = VaR + beta
    heavy = dataclasses.replace(fit, par_ests=pd.Series([1.2, 5.0], index=["xi", "beta"]))
    assert np.isinf(riskmeasures(heavy, [0.99])["sfall"][0])
    with pytest.warns(RuntimeWarning, match="below the threshold"):
        riskmeasures(fit, [0.5])


def test_gpd_argument_checks():
    x = load_dataset("danish")
    with pytest.raises(ValueError, match="EITHER"):
        gpd(x)
    with pytest.raises(ValueError, match="EITHER"):
        gpd(x, threshold=10, nextremes=100)
    with pytest.raises(ValueError, match="method must be 'ml' or 'pwm', got 'mom'"):
        gpd(x, threshold=10, method="mom")


def test_gpd_recovers_parameters():
    from evip.distributions import rgpd
    for xi in (-0.3, 0.0, 0.4):
        y = rgpd(20000, xi, 0.0, 2.0, random_state=3)
        fit = gpd(y, threshold=0.0 - 1e-12)
        assert abs(fit.par_ests["xi"] - xi) < 4 * fit.par_ses["xi"]
        assert abs(fit.par_ests["beta"] - 2.0) < 4 * fit.par_ses["beta"]


def test_gev_recovers_parameters():
    from evip.distributions import rgev
    for xi in (-0.2, 0.0, 0.3):
        y = rgev(5000, xi, 10.0, 2.0, random_state=4)
        fit = gev(y)
        for k, v in (("xi", xi), ("sigma", 2.0), ("mu", 10.0)):
            assert abs(fit.par_ests[k] - v) < 4 * fit.par_ses[k]


def test_summary_text():
    s = str(gpd(load_dataset("danish"), threshold=10))
    assert "GPD fit" in s and "xi" in s and "beta" in s
    assert "block maxima" in str(gev(load_dataset("bmw"), block="year"))


def test_b15_hessian_step_small_parameters():
    """The point-process likelihood factorises, so se(xi) from pot equals
    se(xi) from gpd on the same exceedances. With R's absolute Hessian step
    (legacy) pot's se(xi) on BMW losses is far too small."""
    from evip.potpp import pot
    x = -load_dataset("bmw")
    g, p = gpd(x, threshold=0.025), pot(x, threshold=0.025)
    assert p.par_ses["xi"] == pytest.approx(g.par_ses["xi"], rel=1e-4)
    leg = pot(x, threshold=0.025, legacy=True)
    assert leg.par_ses["xi"] < 0.5 * g.par_ses["xi"]


@pytest.mark.parametrize("shift, scale", [(1000.0, 1.0), (0.0, 1e-6), (1e5, 1e3)])
def test_b20_fits_do_not_depend_on_location_or_units(shift, scale):
    # evir: the 20-day maxima of Siemens returns give xi = 0.147, the same + 1000 give 0.101
    bm = block_maxima(load_dataset("siemens"), 20)[0]
    base, moved = gev(bm), gev(bm * scale + shift)
    assert moved.par_ests["xi"] == pytest.approx(base.par_ests["xi"], abs=1e-5)
    np.testing.assert_allclose(moved.par_ses.to_numpy() / [1, scale, scale],
                               base.par_ses.to_numpy(), rtol=1e-4)
    np.testing.assert_allclose(gumbel(bm * scale + shift).par_ses.to_numpy() / scale,
                               gumbel(bm).par_ses.to_numpy(), rtol=1e-4)
    d = load_dataset("danish")
    g0, g1 = gpd(d, threshold=10), gpd(d * scale + shift, threshold=10 * scale + shift)
    assert g1.par_ests["xi"] == pytest.approx(g0.par_ests["xi"], abs=1e-5)
    np.testing.assert_allclose(g1.par_ses.to_numpy() / [1, scale], g0.par_ses.to_numpy(), rtol=1e-4)
    if shift == 1000.0:
        assert abs(gev(bm + shift, legacy=True).par_ests["xi"] - base.par_ests["xi"]) > 0.04


def test_control_overrides_the_default_settings():
    x = load_dataset("nidd.annual")
    with pytest.warns(RuntimeWarning, match="may not have succeeded"):
        assert gev(x, control={"maxit": 10}).convergence == 1
    assert gev(x, control={"reltol": 1e-8}).converged


def test_b19_gpd_moment_start_outside_the_support():
    # the moment estimate puts the largest excess beyond the end point; evir stays at
    # its starting value (likelihood 1e6) and R then fails on a singular Hessian
    e = np.r_[np.random.default_rng(0).uniform(0.9, 1.1, 30), 2.5]
    with pytest.warns(UserWarning, match="xi = -0.575 < -0.5"):  # B22
        fit = gpd(e, threshold=0.0)
    assert fit.convergence == 0 and fit.nllh_final < 26
    with pytest.warns(RuntimeWarning, match="Hessian is singular"):
        assert gpd(e, threshold=0.0, legacy=True).nllh_final == 1e6
