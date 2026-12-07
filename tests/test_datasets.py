"""The converted datasets must match what R's evir sees, bit for bit."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evip import dataset_info, list_datasets, load_dataset

REF = Path(__file__).parent / "reference" / "datasets"

EXPECTED = {
    # name: (n, first date, last date)
    "bmw": (6146, "1973-01-02", "1996-07-23"),
    "danish": (2167, "1980-01-03", "1990-12-31"),
    "nidd.annual": (35, None, None),
    "nidd.thresh": (154, None, None),
    "siemens": (6146, "1973-01-02", "1996-07-23"),
    "sp.raw": (8415, "1960-01-04", "1993-06-11"),
    "spto87": (6985, "1960-01-05", "1987-10-16"),
}


def test_list():
    assert list_datasets() == sorted(EXPECTED)


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_shape_and_dates(name):
    n, first, last = EXPECTED[name]
    s = load_dataset(name)
    assert len(s) == n and s.dtype == np.float64 and s.name == name
    if first is None:
        assert isinstance(s.index, pd.RangeIndex)
    else:
        assert isinstance(s.index, pd.DatetimeIndex)
        assert str(s.index[0].date()) == first and str(s.index[-1].date()) == last
        assert s.index.is_monotonic_increasing  # non-decreasing; danish has ties


def test_python_friendly_name():
    assert load_dataset("sp_raw").equals(load_dataset("sp.raw"))
    assert dataset_info("nidd_annual")["n"] == 35


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_matches_r_dump(name):
    """Compare against tests/reference/dump_datasets.R output (hex floats)."""
    ref_file = REF / f"{name}.csv"
    if not ref_file.exists():
        pytest.skip("R reference dump not generated")
    ref = pd.read_csv(ref_file, dtype=str)
    s = load_dataset(name)
    ref_values = np.array([float.fromhex(v) for v in ref["value"]])
    np.testing.assert_array_equal(s.to_numpy(), ref_values)  # exact
    if "date" in ref:
        assert list(s.index.strftime("%Y-%m-%d")) == list(ref["date"])


def test_package_pot_is_the_function():
    import evip
    import evip.plot  # noqa: F401  (importing submodules must not rebind it)
    assert callable(evip.pot) and evip.pot.__module__ == "evip.potpp"
