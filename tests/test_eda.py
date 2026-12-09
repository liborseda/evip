"""EDA functions against R's evir (tests/reference/fixtures/eda.json)."""

import numpy as np
import pandas as pd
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
        np.testing.assert_array_equal(out["y"], num(c["y"]))


def test_meplot(fixture):
    for c in fixture("eda")["meplot"]:
        omit = int(scalar(c["omit"]))
        out = meplot(_data(c["data"]), omit=omit, legacy=True)
        np.testing.assert_array_equal(out["threshold"], num(c["x"]))
        np.testing.assert_array_equal(out["mean_excess"], num(c["y"]))
        fixed = meplot(_data(c["data"]), omit=omit)
        # the fixed version drops exactly `omit` points and never adds a NaN
        npts = np.unique(np.asarray(_data(c["data"]), dtype=float)).size - 1
        assert len(fixed) == npts - omit and not fixed.isna().any().any()
        np.testing.assert_array_equal(fixed["mean_excess"], num(c["y"])[: len(fixed)])


def test_meplot_definition():
    x = np.array([1.0, 2, 2, 4, 7])
    out = meplot(x, omit=0)
    np.testing.assert_array_equal(out["threshold"], [1, 2, 4])
    np.testing.assert_array_equal(out["mean_excess"], [(1 + 1 + 3 + 6) / 4, (2 + 5) / 2, 3])


def test_qplot(fixture):
    for c in fixture("eda")["qplot"]:
        xi = scalar(c["xi"])
        for leg in (True, False):
            q = qplot(_data(c["data"]), xi=xi, trim=_opt(c["trim"]),
                      threshold=_opt(c["threshold"]), legacy=leg)
            np.testing.assert_array_equal(q.x, num(c["x"]))
            # legacy: evir's qgpd; default: scipy's. The line is a least-squares
            # fit by SVD, R's lsfit by QR
            np.testing.assert_allclose(q.y, num(c["y"]), rtol=0 if leg else 1e-12)
            np.testing.assert_allclose([q.intercept, q.slope], num(c["coef"]), rtol=1e-14)


def test_hill(fixture):
    for c in fixture("eda")["hill"]:
        kw = dict(option=c["option"], start=int(scalar(c["start"])),
                  end=None if _opt(c["end"]) is None else int(_opt(c["end"])), p=_opt(c["p"]))
        x = _data(c["data"])
        out = hill(x, legacy=True, **kw)
        np.testing.assert_array_equal(out["k"], num(c["x"]))
        np.testing.assert_array_equal(out["estimate"], num(c["y"]))
        fixed = hill(x, **kw)
        has_nonpos = (np.asarray(x) <= 0).any()
        if c["option"] == "quantile" and has_nonpos:
            # B12: evir uses the count of positive data as n
            n, npos = len(x), int((np.asarray(x) > 0).sum())
            xi_k = hill(x, option="xi", start=kw["start"], end=kw["end"])["estimate"].to_numpy()
            ratio = fixed["estimate"].to_numpy() / num(c["y"])
            np.testing.assert_allclose(ratio, (n / npos) ** -xi_k, rtol=1e-14)
        else:
            np.testing.assert_array_equal(fixed["estimate"], num(c["y"]))


def test_hill_quantile_warns_where_evir_says_the_graph_may_look_strange():
    with pytest.warns(RuntimeWarning, match="extrapolate"):
        hill(load_dataset("danish"), option="quantile", p=0.5)


def test_hill_end_capped():
    x = -load_dataset("bmw")
    npos = int((x > 0).sum())
    assert hill(x, end=10**6)["k"].iloc[0] == npos
    assert hill(x, end=10**6, legacy=True)["estimate"].isna().any()  # evir's NA rows
    five = [1.0, 2, 3, 4, 5]  # fewer than start = 15: R's 5:15 runs upwards
    assert hill(five)["k"].tolist() == [5]
    assert hill(five, legacy=True)["k"].tolist() == list(range(5, 16))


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
        for col in ("number", "record", "trial", "expected", "se"):
            np.testing.assert_array_equal(out[col], num(c[col]))


def test_exindex(fixture):
    for c in fixture("eda")["exindex"]:
        b = c["block"] if isinstance(c["block"], str) else int(scalar(c["block"]))
        kw = dict(start=int(scalar(c["start"])),
                  end=None if _opt(c["end"]) is None else int(_opt(c["end"])))
        x = _data(c["data"])
        out = exindex(x, b, legacy=True, **kw)
        for col in ("N", "K", "un", "theta2", "theta"):
            np.testing.assert_array_equal(out[col], num(c[col]), err_msg=f"{c['data']} {b} {col}")


def test_records_ignore_nan():
    out = records([1.0, np.nan, 3, 2, 5])
    assert out["record"].tolist() == [1, 3, 5]
    assert out["trial"].tolist() == [1, 2, 4]
    assert records([np.nan]).empty


def test_exindex_two_calendar_blocks_round_their_mean_length():
    days = pd.date_range("2020-01-01", "2021-12-31", freq="D")  # 366 + 365 days
    x = pd.Series(np.random.default_rng(1).standard_normal(days.size), index=days)
    assert exindex(x, "year").attrs["r"] == 366  # R: round(365.5)


def test_b4_exindex_leaves_out_the_chronological_first_and_last_block():
    # Oct 1990 has 7 days here. evir sorts the month keys as strings and leaves out
    # Nov 1990 and Oct 1991 instead: r = round(372 / 13) = 29, not round(395 / 13) = 30.
    # R (TZ=UTC): x <- sin(1:433) + (1:433) / 1000, daily times from 1990-10-25;
    # sprintf("%a", exindex(x, "month", start = 2)[1, "theta"])
    days = pd.date_range("1990-10-25", "1991-12-31", freq="D")
    t = np.arange(1, days.size + 1)
    x = pd.Series(np.sin(t) + t / 1000, index=days)
    legacy = exindex(x, "month", start=2, legacy=True)
    assert (legacy.attrs["r"], exindex(x, "month").attrs["r"]) == (29, 30)
    assert legacy["theta"].iloc[0] == float.fromhex("0x1.b30da21d673b6p-2")


def test_exindex_iid_near_one():
    rng = np.random.default_rng(1)
    x = rng.standard_t(4, 20000)
    out = exindex(x, 100, start=5, end=40)
    assert abs(np.median(out["theta"]) - 1) < 0.15
