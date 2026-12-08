"""Input handling: awkward or invalid input gets a documented fix-up or a clear error."""

import warnings

import numpy as np
import pandas as pd
import pytest

import evip
from evip.utils import decluster


def _series(n=1500, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2000-01-01", periods=n, freq="D")
    return pd.Series(rng.exponential(size=n), index=idx)


# ------------------------------------------------------- unsorted times (B18)
def test_pot_sorts_an_unsorted_index():
    s = _series()
    with pytest.warns(UserWarning, match="not sorted"):
        a = evip.pot(s.sample(frac=1, random_state=1), threshold=2.0)
    b = evip.pot(s, threshold=2.0)
    np.testing.assert_array_equal(a.par_ests.to_numpy(), b.par_ests.to_numpy())
    assert a.span == b.span and a.period == b.period


def test_a_sorted_index_does_not_warn():
    s = _series()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        evip.pot(s, threshold=2.0)
        decluster(s[s > 1.5], run=3)


def test_decluster_sorts_an_unsorted_index():
    ex = _series()
    ex = ex[ex > 1.5]
    with pytest.warns(UserWarning, match="not sorted"):
        a = decluster(ex.sample(frac=1, random_state=2), run=3)
    pd.testing.assert_series_equal(a, decluster(ex, run=3))


def test_missing_times_are_an_error():
    s = _series(50)
    s.index = pd.DatetimeIndex([pd.NaT, *s.index[1:]])
    with pytest.raises(ValueError, match="missing"):
        evip.pot(s, threshold=1.0)
    with pytest.raises(ValueError, match="missing"):
        decluster(s, run=1)
