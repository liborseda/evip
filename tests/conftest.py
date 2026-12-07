"""Helpers for loading the R reference fixtures (tests/reference/fixtures)."""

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


@pytest.fixture(scope="session")
def fixture():
    def load(name):
        path = FIXTURES / f"{name}.json"
        if not path.exists():
            pytest.skip(f"R fixture {name} not generated (run tests/reference/generate_reference.R)")
        return json.loads(path.read_text())
    return load
