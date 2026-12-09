"""Bivariate POT (gpdbiv, interpret_gpdbiv) against R (fixtures/bvpot.json)."""

import dataclasses
import math
import warnings

import numpy as np
import pandas as pd
import pytest
from conftest import num, scalar

from evip import load_dataset
from evip.bvpot import _bv_nll, _bv_nll_legacy, gpdbiv, interpret_gpdbiv

B, S = -load_dataset("bmw"), -load_dataset("siemens")


def _opt(v, cast=float):
    x = scalar(v)
    return None if np.isnan(x) else cast(x)


def _kw(c):
    return dict(u1=_opt(c["u1_arg"]), u2=_opt(c["u2_arg"]), ne1=_opt(c["ne1"], int),
                ne2=_opt(c["ne2"], int), global_fit=bool(c["global"]))


@pytest.fixture(scope="module")
def cases(fixture):
    return fixture("bvpot")["gpdbiv"]


def _check(f, r):
    # bit-exact but for the standard errors (matrix inversion: R's LAPACK vs numpy's)
    assert f.u1 == scalar(r["u1"]) and f.u2 == scalar(r["u2"])
    assert f.ne1 == scalar(r["ne1"]) and f.ne2 == scalar(r["ne2"])
    assert f.lambda1 == scalar(r["lambda1"]) and f.lambda2 == scalar(r["lambda2"])
    np.testing.assert_array_equal(f.data1, num(r["data1"]))
    np.testing.assert_array_equal(f.data2, num(r["data2"]))
    np.testing.assert_array_equal(f.delta1, num(r["delta1"]) == 1)
    np.testing.assert_array_equal(f.delta2, num(r["delta2"]) == 1)
    assert f.alpha == scalar(r["alpha"])
    assert f.alpha_se == pytest.approx(scalar(r["alpha_se"]), rel=1e-14)
    for k in ("par_ests1", "par_ests2"):
        np.testing.assert_array_equal(getattr(f, k).to_numpy(), num(r[k]))
    for k in ("par_ses1", "par_ses2"):
        np.testing.assert_allclose(getattr(f, k).to_numpy(), num(r[k]), rtol=1e-14)
    assert f.nllh_final == scalar(r["nllh_final"])
    assert f.convergence == scalar(r["converged"])


def test_legacy_matches_r(cases):
    for c in cases:
        f = gpdbiv(B, S, legacy=True, **_kw(c))
        _check(f, c["default"])
        for pt in c["interpret"]:
            got = interpret_gpdbiv(f, scalar(pt["x"]), scalar(pt["y"]))
            np.testing.assert_array_equal(got.to_numpy(), num(pt["probs"]))


@pytest.mark.filterwarnings("ignore:one-dimensional optimization by Nelder-Mead")
def test_legacy_nelder_mead_matches_r_tight(cases):
    for c in cases:
        f = gpdbiv(B, S, legacy=True, method="Nelder-Mead",
                   control={"reltol": 1e-14, "maxit": 100000}, **_kw(c))
        _check(f, c["tight"])


def test_legacy_likelihood_at_start(cases):
    # gpdbiv(..., control = list(maxit = 0)) returns the likelihood at the start
    for c in cases:
        f = gpdbiv(B, S, legacy=True, control={"maxit": 0}, **_kw(c))
        assert f.nllh_final == scalar(c["nllh_start"])


def _data_dict(fit):
    x1, x2 = B.to_numpy(), S.to_numpy()
    e1, e2 = x1 > fit.u1, x2 > fit.u2
    both = e1 & e2
    return {"u1": fit.u1, "u2": fit.u2, "lambda1": fit.lambda1, "lambda2": fit.lambda2,
            "x1": x1[e1], "x2": x2[e2], "joint1": both[e1], "joint2": both[e2],
            "n00": int(np.sum(~e1 & ~e2)), "n": x1.size,
            "exceed_idx": np.flatnonzero(e1 | e2),
            "exceed_rows": [(a, b, c, d) for a, b, c, d in zip(x1, x2, e1, e2) if c or d]}


def test_default_likelihood_equals_legacy_where_feasible():
    fit = gpdbiv(B, S, ne1=100, ne2=100)
    d = _data_dict(fit)
    m0 = np.r_[fit.par_ests1.to_numpy(), fit.par_ests2.to_numpy()]
    rng = np.random.default_rng(1)
    for _ in range(20):
        a = rng.uniform(0.05, 0.98)
        m = m0 * rng.uniform(0.6, 1.4, 4)
        assert _bv_nll(a, m, d) == pytest.approx(_bv_nll_legacy(a, m, d), rel=1e-11)
    # infeasible points: legacy has a 1e6 penalty / NaN, default inf
    assert _bv_nll(1.0, m0, d) == math.inf and _bv_nll_legacy(1.0, m0, d) == 1e6
    bad = m0.copy()
    bad[0] = -0.9  # ξ1 < 0 puts the largest exceedances beyond the end point
    assert _bv_nll(0.6, bad, d) == math.inf and math.isnan(_bv_nll_legacy(0.6, bad, d))


def test_default_xi_zero_limit():
    fit = gpdbiv(B, S, ne1=100, ne2=100)
    d = _data_dict(fit)
    m = np.r_[0.0, 0.012, 0.0, 0.007]
    lim = [_bv_nll(0.6, m + np.r_[e, 0, e, 0], d) for e in (1e-7, -1e-7)]
    assert _bv_nll(0.6, m, d) == pytest.approx(np.mean(lim), rel=1e-9)


def test_default_global_reaches_r_tight_optimum(cases):
    for c in cases:
        if not c["global"]:
            continue
        f = gpdbiv(B, S, **_kw(c))
        r, rb = c["tight"], c["default"]
        assert f.nllh_final <= scalar(r["nllh_final"]) + 1e-8
        assert f.nllh_final < scalar(rb["nllh_final"]) - 1e-3  # evir's BFGS stops short (B11)
        assert f.alpha == pytest.approx(scalar(r["alpha"]), rel=1e-6)
        np.testing.assert_allclose(f.par_ests2.to_numpy(), num(r["par_ests2"]), rtol=1e-5)


def test_default_margin_only_is_minimum(cases):
    for c in cases:
        if c["global"]:
            continue
        f = gpdbiv(B, S, **_kw(c))
        with pytest.warns(RuntimeWarning, match="one-dimensional"):  # R's optim warns too
            g = gpdbiv(B, S, method="Nelder-Mead", control={"reltol": 1e-15, "maxit": 10**5},
                       **_kw(c))
        assert f.alpha == pytest.approx(g.alpha, rel=1e-7)
        assert f.nllh_final <= g.nllh_final + 1e-10
        # the margins are the default (fully converged) GPD fits
        assert f.par_ests1.equals(f.margins[0].par_ests)


def test_default_ses_use_relative_step(cases):
    # global fit: compare with a Hessian computed with a much smaller step
    from evip._rcompat import optimhess
    c = next(c for c in cases if c["global"])
    f = gpdbiv(B, S, **_kw(c))
    d = _data_dict(f)
    par = np.r_[f.alpha, f.par_ests1.to_numpy(), f.par_ests2.to_numpy()]
    h = optimhess(lambda th: _bv_nll(th[0], th[1:], d), par, ndeps=3e-5 * np.abs(par))
    ses = np.sqrt(np.diag(np.linalg.inv(h)))
    got = np.r_[f.alpha_se, f.par_ses1.to_numpy(), f.par_ses2.to_numpy()]
    np.testing.assert_allclose(got, ses, rtol=1e-5)


def test_interpret_default_vs_legacy_formulas():
    f = gpdbiv(B, S, ne1=100, ne2=100)
    for x, y in [(0.05, 0.05), (0.04, 0.06), (0.1, 0.1)]:
        a = interpret_gpdbiv(f, x, y)
        b = interpret_gpdbiv(f, x, y, legacy=True)
        np.testing.assert_allclose(a.to_numpy(), b.to_numpy(), rtol=1e-11)
        assert a["p12"] <= min(a["p1"], a["p2"]) and a["p12"] >= a["p1p2"]
    with pytest.raises(ValueError, match="below x threshold"):
        interpret_gpdbiv(f, 0.0, 0.05)


def test_interpret_xi_zero():
    f = gpdbiv(B, S, ne1=100, ne2=100)
    f.par_ests1 = pd.Series([0.0, 0.012], index=["xi", "beta"])
    p = interpret_gpdbiv(f, 0.05, 0.05)
    assert p["p1"] == pytest.approx(f.lambda1 * math.exp(-(0.05 - f.u1) / 0.012), rel=1e-14)


def test_interpret_strong_dependence_b21():
    # R: out <- gpdbiv(-bmw, -siemens, ne1 = 100, ne2 = 100); out$alpha <- 0.005
    #    sprintf("%a", interpret.gpdbiv(out, 0.08, 0.08))
    r = [float.fromhex(h) for h in ("0x1.f185d0a9b7p-11", "0x1.38a729a733p-11",
                                    "0x1.95167d2875p-10", "0x1.2fcffac6aac93p-21",
                                    "0x1.a0e019ce1103ep+0", "0x1.4baf830866888p+1")]
    f = dataclasses.replace(gpdbiv(B, S, ne1=100, ne2=100, legacy=True), alpha=0.005)
    np.testing.assert_array_equal(interpret_gpdbiv(f, 0.08, 0.08).to_numpy(), r)
    p = interpret_gpdbiv(f, 0.08, 0.08, legacy=False)  # nearly complete dependence
    assert p["p12"] <= p["p2"] and p["p12"] == pytest.approx(p["p2"], rel=1e-14)
    assert p["p1_given_2"] <= 1 and p["p2_given_1"] == pytest.approx(p["p2"] / p["p1"], rel=1e-14)
    assert f.dep_func(1e4, 1e4) == pytest.approx(2 ** 0.005 * 1e-4, rel=1e-14)  # not 0


def test_control_needs_an_optimiser_that_takes_it():
    with pytest.raises(ValueError, match="control"):
        gpdbiv(B, S, ne1=100, ne2=100, control={"maxit": 10})


def test_unconverged_joint_fit_warns_once():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        gpdbiv(B, S, ne1=100, ne2=100, global_fit=True, control={"maxit": 5})
    assert sum("may not have succeeded" in str(x.message) for x in w) == 1


def test_pairing():
    b2 = B.iloc[10:]
    with pytest.warns(UserWarning, match="common index"):
        f = gpdbiv(b2, S, ne1=100, ne2=100)
    assert f.n == len(b2)
    with pytest.raises(ValueError, match="differ in length"):
        gpdbiv(B.to_numpy()[10:], S.to_numpy(), ne1=100, ne2=100)
    with pytest.raises(ValueError, match="EITHER"):
        gpdbiv(B, S, ne1=100, u1=0.03, ne2=100)
