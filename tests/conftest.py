"""Helpers for loading the R reference fixtures (tests/reference/fixtures)."""

import functools
import json
import sys
from pathlib import Path

import numpy as np
import pytest

FIXTURES = Path(__file__).parent / "reference" / "fixtures"

# R made the fixtures on x86-64 Linux (80-bit long double, glibc's libm), where
# evip's legacy results are R's bit for bit. Elsewhere long double is double and
# libm rounds differently, so legacy sums move in the last bits and Nelder-Mead
# takes another path from there: fitted values move by up to ~1e-5.
REFERENCE_PLATFORM = sys.platform == "linux" and np.finfo(np.longdouble).nmant == 63
PORTABLE_RTOL = 1e-5


def num(v):
    """Decode a fixture numeric vector (hex-float strings, null = NA) to an array."""
    return np.array([np.nan if s is None else float.fromhex(s) for s in v])


def scalar(v):
    return float(num(v)[0])


def assert_r(actual, desired, rtol=0.0, atol=0.0, **kw):
    """``actual`` is R's ``desired`` to ``rtol`` and ``atol`` (exactly by default)
    on the reference platform, to at least ``PORTABLE_RTOL`` elsewhere. For values
    that pass through long double, libm or an optimiser; plain IEEE arithmetic and
    data that evip only selects or orders match R exactly everywhere."""
    rtol = rtol if REFERENCE_PLATFORM else max(rtol, PORTABLE_RTOL)
    np.testing.assert_allclose(actual, desired, rtol=rtol, atol=atol, **kw)


def corr(v):
    """The correlation matrix of a covariance matrix."""
    return v / np.sqrt(np.outer(np.diag(v), np.diag(v)))


@pytest.fixture(scope="session")
def fixture():
    """``fixture(name)``: the parsed ``fixtures/<name>.json``. The fixtures are
    committed (regenerate them with ``reference/generate_reference.R``), so a
    missing one is an error, not a skip."""
    return functools.cache(lambda name: json.loads((FIXTURES / f"{name}.json").read_text()))
