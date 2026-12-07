"""lowess and acf ports against R (fixtures/plothelpers.json)."""

import numpy as np
from conftest import num, scalar

from evip._rcompat import acf, lowess


def test_lowess_matches_r(fixture):
    for c in fixture("plothelpers")["lowess"]:
        x, y = lowess(num(c["x"]), num(c["y"]), f=scalar(c["f"]), iter=int(scalar(c["iter"])))
        np.testing.assert_array_equal(x, num(c["fit_x"]))
        np.testing.assert_allclose(y, num(c["fit_y"]), rtol=1e-10, atol=1e-12)


def test_acf_matches_r(fixture):
    a = fixture("plothelpers")["acf"]
    np.testing.assert_allclose(acf(num(a["x"]), 20), num(a["acf"]), rtol=1e-12, atol=1e-14)
    d = acf(np.arange(10.0) ** 2)
    assert d.size == 10 and d[0] == 1
    assert num(a["acf_default"]).size == acf(np.ones(109) + np.arange(109) % 3).size
