"""Helpers for loading the R reference fixtures (tests/reference/fixtures)."""

import functools
import json
from pathlib import Path

import numpy as np
import pytest

FIXTURES = Path(__file__).parent / "reference" / "fixtures"


def num(v):
    """Decode a fixture numeric vector (hex-float strings, null = NA) to an array."""
    return np.array([np.nan if s is None else float.fromhex(s) for s in v])


def scalar(v):
    return float(num(v)[0])


def corr(v):
    """The correlation matrix of a covariance matrix."""
    return v / np.sqrt(np.outer(np.diag(v), np.diag(v)))


@pytest.fixture(scope="session")
def fixture():
    """``fixture(name)``: the parsed ``fixtures/<name>.json``. The fixtures are
    committed (regenerate them with ``reference/generate_reference.R``), so a
    missing one is an error, not a skip."""
    return functools.cache(lambda name: json.loads((FIXTURES / f"{name}.json").read_text()))
