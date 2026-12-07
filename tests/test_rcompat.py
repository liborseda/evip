import numpy as np
import pytest
from conftest import num, scalar

from evip import _rcompat as rc


def test_ppoints(fixture):
    for case in fixture("rcompat")["ppoints"]:
        n = int(scalar(case["n"]))
        np.testing.assert_array_equal(rc.ppoints(n), num(case["p"]))
        np.testing.assert_array_equal(rc.ppoints(np.arange(n) * 1.0), num(case["p"])) if n > 1 else None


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
        np.testing.assert_allclose(sx, num(case["sx"]), rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(sy, num(case["sy"]), rtol=1e-12, atol=1e-12)


def test_spline_default_n():
    x = [9, 7, 4, 2, 1]
    sx, _ = rc.spline(x, [1, 3, 2, 5, 4])
    assert sx.size == 15 and sx[0] == 1 and sx[-1] == 9


def test_spline_reproduces_cubic():
    # fmm end conditions are exact for cubic polynomials
    x = np.array([0.0, 0.7, 1.5, 2.0, 3.1, 4.0])
    f = lambda t: 2 - t + 0.5 * t**2 - 0.3 * t**3
    sx, sy = rc.spline(x, f(x), n=50)
    np.testing.assert_allclose(sy, f(sx), rtol=1e-12, atol=1e-12)


def test_optimhess(fixture):
    oh = fixture("rcompat")["optimhess"]
    rosen = lambda th: 100 * (th[1] - th[0] ** 2) ** 2 + (1 - th[0]) ** 2 + np.exp(th[2] * th[0])
    np.testing.assert_allclose(rc.optimhess(rosen, num(oh["rosen_par"])),
                               num(oh["rosen_hess"]).reshape(3, 3), rtol=1e-9)

    exc = num(oh["gpd_excess"])

    def nll(theta):
        xi, beta = theta
        if beta <= 0 or (xi <= 0 and exc.max() > -beta / xi):
            return 1e6
        y = np.log1p(xi * exc / beta) / xi
        return exc.size * np.log(beta) + (1 + xi) * y.sum()

    for par, hess in (("gpd_par", "gpd_hess"), ("gpd_par2", "gpd_hess2")):
        np.testing.assert_allclose(rc.optimhess(nll, num(oh[par])),
                                   num(oh[hess]).reshape(2, 2), rtol=1e-7)


def test_r_var():
    assert rc.r_var([1, 2, 3, 4]) == pytest.approx(5 / 3)
