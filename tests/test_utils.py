import numpy as np
import pandas as pd
import pytest
from conftest import num, scalar

from evip import load_dataset
from evip.utils import decluster, findthresh


def test_findthresh_matches_r(fixture):
    f = fixture("findthresh")
    danish, bmw = load_dataset("danish"), load_dataset("bmw")
    np.testing.assert_array_equal(findthresh(danish, num(f["danish_ne"]).astype(int)), num(f["danish"]))
    np.testing.assert_array_equal(findthresh(bmw, num(f["bmw_ne"]).astype(int)), num(f["bmw"]))
    np.testing.assert_array_equal(findthresh(num(f["ties_data"]), num(f["ties_ne"]).astype(int)),
                                  num(f["ties"]))


def test_findthresh_scalar_and_errors():
    assert isinstance(findthresh([3, 1, 2], 1), float)
    assert findthresh([3, 1, 2], 1) == 2.0
    for bad in (0, 4, 1.5):
        with pytest.raises(ValueError):
            findthresh([3, 1, 2], bad)
    assert findthresh([3, np.nan, 1, 2], 2) == 1.0  # NaN dropped like R's sort


def test_findthresh_exceedance_count():
    danish = load_dataset("danish").to_numpy()
    for ne in (10, 100, 500):
        assert (danish > findthresh(danish, ne)).sum() >= ne


def test_decluster_matches_r(fixture):
    f = fixture("decluster")
    for case in f["cases"]:
        u, run = scalar(case["threshold"]), scalar(case["run"])
        if case["dataset"] == "numeric":
            y = num(case["y"])
            s = pd.Series(y, index=np.arange(1, y.size + 1))
            out = decluster(s[s > u], run)
            np.testing.assert_array_equal(out.index.to_numpy(), num(case["times"]))
        else:
            s = load_dataset(case["dataset"])
            if case["negate"]:
                s = -s
            out = decluster(s[s > u], run)
            days = (out.index - pd.Timestamp("1970-01-01")) / pd.Timedelta(days=1)
            np.testing.assert_array_equal(days.to_numpy(), num(case["days"]))
        np.testing.assert_array_equal(out.to_numpy(), num(case["values"]))


def test_decluster_too_large(fixture):
    assert fixture("decluster")["run_too_large_errors"] is True
    s = load_dataset("danish")
    with pytest.raises(ValueError, match="too large"):
        decluster(s[s > 10], 5000)


def test_decluster_plain_array():
    x = np.array([5.0, 6.0, 1.0, 1.0, 1.0, 9.0, 2.0, 1.0, 1.0, 7.0])
    s = pd.Series(x)
    exc = s[s > 1.5]  # times 0,1,5,6,9
    out = decluster(exc, run=2)
    assert out.index.tolist() == [1, 5, 9] and out.tolist() == [6.0, 9.0, 7.0]
