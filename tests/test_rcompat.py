import math

import numpy as np
import pytest
from conftest import num, scalar

from evip import _rcompat as rc


def test_ppoints(fixture):
    for case in fixture("rcompat")["ppoints"]:
        n = int(scalar(case["n"]))
        np.testing.assert_array_equal(rc.ppoints(n), num(case["p"]))


def test_seq_length_exact(fixture):
    for case in fixture("rcompat")["seq"]:
        a, b, n = scalar(case["from"]), scalar(case["to"]), int(scalar(case["n"]))
        s = rc.seq_length(a, b, n)
        np.testing.assert_array_equal(s, num(case["seq"]))
        np.testing.assert_array_equal(np.trunc(s), num(case["trunc"]))


def test_spline_fmm(fixture):
    for case in fixture("rcompat")["spline"]:
        x, y, n = num(case["x"]), num(case["y"]), int(scalar(case["n"]))
        sx, sy = rc.spline(x, y, n=n)
        np.testing.assert_array_equal(sx, num(case["sx"]))
        np.testing.assert_array_equal(sy, num(case["sy"]))


def test_spline_reproduces_cubic():
    # fmm end conditions are exact for cubic polynomials
    x = np.array([0.0, 0.7, 1.5, 2.0, 3.1, 4.0])

    def f(t):
        return 2 - t + 0.5 * t**2 - 0.3 * t**3

    sx, sy = rc.spline(x, f(x), n=50)
    np.testing.assert_allclose(sy, f(sx), rtol=1e-12, atol=1e-12)


def test_optimhess_is_exact(fixture):
    # the test functions in R's arithmetic: x^2 = x * x, libm exp/log, long-double sum
    oh = fixture("rcompat")["optimhess"]

    def rosen(th):
        a, b = th[1] - th[0] * th[0], 1 - th[0]
        return 100 * (a * a) + b * b + math.exp(th[2] * th[0])

    np.testing.assert_array_equal(rc.optimhess(rosen, num(oh["rosen_par"])),
                                  num(oh["rosen_hess"]).reshape(3, 3))
    exc = [float(e) for e in num(oh["gpd_excess"])]

    def nll(theta):
        xi, beta = float(theta[0]), float(theta[1])
        if beta <= 0 or (xi <= 0 and max(exc) > -beta / xi):
            return 1e6
        y = [math.log(1 + (xi * t) / beta) / xi for t in exc]
        return len(exc) * math.log(beta) + (1 + xi) * rc.r_sum(y)

    for par, hess in (("gpd_par", "gpd_hess"), ("gpd_par2", "gpd_hess2")):
        np.testing.assert_array_equal(rc.optimhess(nll, num(oh[par])),
                                      num(oh[hess]).reshape(2, 2))


@pytest.mark.skipif(np.finfo(np.longdouble).nmant != 63,
                    reason="R's sums on x86-64 accumulate in 80-bit long double")
def test_sums_are_r_long_double_sums():
    # R: sprintf("%a", c(mean(x), var(x), sum(x), mean(y), sum(y), var(y)));
    # double-precision sums give 0.62 for mean(x) and 0 for sum(y)
    x, y = np.array([1e16, 1, -1e16, 3, 0.1]), np.array([1, 1e-17, 1e-17, 1e-17, 1e-17, -1])
    got = [rc.r_mean(x), rc.r_var(x), rc.r_sum(x), rc.r_mean(y), rc.r_sum(y), rc.r_var(y)]
    assert [float(v).hex() for v in got] == [
        "0x1.a3be76c8b4396p-1", "0x1.3b8b5b5056e17p+105", "0x1.0666666666666p+2",
        "0x1.ec00000000000p-58", "0x1.7000000000000p-55", "0x1.999999999999ap-2"]
    # R: sprintf("%a", cumsum(c(1e16, 1, 1))); a double running sum stays at 1e16
    assert [float(v).hex() for v in rc.r_cumsum([1e16, 1, 1])] == [
        "0x1.1c37937e08000p+53", "0x1.1c37937e08000p+53", "0x1.1c37937e08001p+53"]


def test_r_pow_follows_r():
    assert rc.r_pow(1.1, 2) == 1.1 * 1.1               # R's x^2 is x * x
    assert rc.r_pow(1e200, 3) == math.inf               # Inf, not OverflowError
    assert rc.r_pow(-1e200, 3) == -math.inf
    assert rc.r_pow(0.0, -1) == math.inf
    assert math.isnan(rc.r_pow(-8.0, 1 / 3))            # NaN, not a complex number


def test_lowess_matches_r(fixture):
    for c in fixture("plothelpers")["lowess"]:
        x, y = rc.lowess(num(c["x"]), num(c["y"]), f=scalar(c["f"]), iter=int(scalar(c["iter"])))
        np.testing.assert_array_equal(x, num(c["fit_x"]))
        np.testing.assert_array_equal(y, num(c["fit_y"]))


def test_acf_matches_r(fixture):
    a = fixture("plothelpers")["acf"]
    np.testing.assert_array_equal(rc.acf(num(a["x"]), 20), num(a["acf"]))
    d = rc.acf(np.arange(10.0) ** 2)
    assert d.size == 10 and d[0] == 1
    assert num(a["acf_default"]).size == rc.acf(np.ones(109) + np.arange(109) % 3).size
    assert np.isnan(rc.acf(np.ones(5))).all()  # 0/0, quietly, as R
