"""EDA functions against R's evir (tests/reference/fixtures/eda.json)."""

import numpy as np
import pytest
from conftest import num, scalar

from evip import load_dataset
from evip.eda import emplot, exindex, hill, meplot, qplot, records


def _data(name):
    if name == "ties":
        return np.array([1, 2, 2, 3, 3, 3, 4, 5, 5, 6, 7, 7, 7, 7, 8, 9, 10, 10.0])
    neg = name.startswith("-")
    s = load_dataset(name.lstrip("-"))
    return -s if neg else s


def _opt(v):
    if v is None or isinstance(v, str):
        return v
    x = scalar(v)
    return None if np.isnan(x) else x


def test_emplot(fixture):
    for c in fixture("eda")["emplot"]:
        out = emplot(_data(c["data"]))
        np.testing.assert_array_equal(out["x"], num(c["x"]))
        np.testing.assert_allclose(out["y"], num(c["y"]), rtol=1e-15)


def test_meplot(fixture):
    for c in fixture("eda")["meplot"]:
        omit = int(scalar(c["omit"]))
        out = meplot(_data(c["data"]), omit=omit, legacy=True)
        np.testing.assert_array_equal(out["threshold"], num(c["x"]))
        np.testing.assert_allclose(out["mean_excess"], num(c["y"]), rtol=1e-13, equal_nan=True)
        fixed = meplot(_data(c["data"]), omit=omit)
        # the fixed version drops exactly `omit` points and never adds a NaN
        npts = np.unique(np.asarray(_data(c["data"]), dtype=float)).size - 1
        assert len(fixed) == npts - omit and not fixed.isna().any().any()
        np.testing.assert_allclose(fixed["mean_excess"], num(c["y"])[: len(fixed)], rtol=1e-13)


def test_meplot_definition():
    x = np.array([1.0, 2, 2, 4, 7])
    out = meplot(x, omit=0)
    np.testing.assert_array_equal(out["threshold"], [1, 2, 4])
    np.testing.assert_allclose(out["mean_excess"], [(1 + 1 + 3 + 6) / 4, (2 + 5) / 2, 3])


def test_qplot(fixture):
    for c in fixture("eda")["qplot"]:
        xi = scalar(c["xi"])
        for leg in (True, False):
            q = qplot(_data(c["data"]), xi=xi, trim=_opt(c["trim"]),
                      threshold=_opt(c["threshold"]), legacy=leg)
            np.testing.assert_array_equal(q.x, num(c["x"]))
            np.testing.assert_allclose(q.y, num(c["y"]), rtol=1e-12)
            np.testing.assert_allclose([q.intercept, q.slope], num(c["coef"]), rtol=1e-9)


def test_hill(fixture):
    for c in fixture("eda")["hill"]:
        kw = dict(option=c["option"], start=int(scalar(c["start"])),
                  end=None if _opt(c["end"]) is None else int(_opt(c["end"])), p=_opt(c["p"]))
        x = _data(c["data"])
        out = hill(x, legacy=True, **kw)
        np.testing.assert_array_equal(out["k"], num(c["x"]))
        np.testing.assert_allclose(out["estimate"], num(c["y"]), rtol=1e-12, equal_nan=True)
        fixed = hill(x, **kw)
        has_nonpos = (np.asarray(x) <= 0).any()
        if c["option"] == "quantile" and has_nonpos:
            # B12: evir uses the count of positive data as n
            n, npos = len(x), int((np.asarray(x) > 0).sum())
            xi_k = hill(x, option="xi", start=kw["start"], end=kw["end"])["estimate"].to_numpy()
            ratio = fixed["estimate"].to_numpy() / num(c["y"])
            np.testing.assert_allclose(ratio, (n / npos) ** -xi_k, rtol=1e-10)
        else:
            np.testing.assert_allclose(fixed["estimate"], num(c["y"]), rtol=1e-12, equal_nan=True)


def test_hill_end_capped():
    x = -load_dataset("bmw")
    npos = int((x > 0).sum())
    assert hill(x, end=10**6)["k"].iloc[0] == npos
    assert hill(x, end=10**6, legacy=True)["estimate"].isna().any()  # evir's NA rows


def test_hill_quantile_consistent_with_gpd_tail():
    # For Pareto data the Hill quantile at large k is close to the true quantile.
    rng = np.random.default_rng(0)
    alpha = 2.0
    x = rng.pareto(alpha, 200000) + 1  # P(X > t) = t^-alpha
    est = hill(x, option="quantile", p=0.999, start=2000, end=2000)["estimate"].iloc[0]
    assert est == pytest.approx(0.001 ** (-1 / alpha), rel=0.05)


def test_records(fixture):
    for c in fixture("eda")["records"]:
        out = records(_data(c["data"]))
        for col in ("number", "record", "trial"):
            np.testing.assert_array_equal(out[col], num(c[col]))
        for col in ("expected", "se"):
            np.testing.assert_allclose(out[col], num(c[col]), rtol=1e-14)


def test_exindex(fixture):
    for c in fixture("eda")["exindex"]:
        b = c["block"] if isinstance(c["block"], str) else int(scalar(c["block"]))
        kw = dict(start=int(scalar(c["start"])),
                  end=None if _opt(c["end"]) is None else int(_opt(c["end"])))
        x = _data(c["data"])
        out = exindex(x, b, legacy=True, **kw)
        for col in ("N", "K", "un"):
            np.testing.assert_array_equal(out[col], num(c[col]), err_msg=f"{c['data']} {b} {col}")
        for col in ("theta2", "theta"):
            np.testing.assert_allclose(out[col], num(c[col]), rtol=1e-12)


def test_exindex_block_length_chronological():
    x = -load_dataset("bmw")
    legacy = exindex(x, "month", legacy=True)
    fixed = exindex(x, "month")
    months = x.groupby(x.index.to_period("M")).size().to_numpy()
    assert fixed.attrs["r"] == round(months[1:-1].mean())
    # evir's string order picks other "first/last" months
    assert legacy.attrs["r"] in (20, 21, 22) and fixed.attrs["r"] in (20, 21, 22)


def test_exindex_iid_near_one():
    rng = np.random.default_rng(1)
    x = rng.standard_t(4, 20000)
    out = exindex(x, 100, start=5, end=40)
    assert abs(np.median(out["theta"]) - 1) < 0.15
