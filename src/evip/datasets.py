"""Datasets shipped with evir, converted from the original ``.rda`` files.

In evir the time-indexed datasets are numeric vectors with a ``times``
attribute (POSIXct). Here they are returned as a :class:`pandas.Series`
with a :class:`pandas.DatetimeIndex` named ``"date"``, which is the
representation the rest of evip uses for irregular time series.
The original observation order is kept (``danish`` has repeated dates).
"""

from __future__ import annotations

import json
from functools import cache
from importlib import resources

import numpy as np
import pandas as pd

__all__ = ["load_dataset", "list_datasets", "dataset_info"]

_PKG = "evip.data"


@cache
def _manifest() -> dict:
    return json.loads(resources.files(_PKG).joinpath("manifest.json").read_text(encoding="utf-8"))


def list_datasets() -> list[str]:
    """Names of the available datasets (evir names, e.g. ``"nidd.annual"``)."""
    return sorted(_manifest())


def dataset_info(name: str) -> dict:
    """Metadata for one dataset: size, date range, description and source."""
    return dict(_manifest()[_canonical(name)])


def _canonical(name: str) -> str:
    # Accept both the R name ("sp.raw") and a Python-friendly one ("sp_raw").
    m = _manifest()
    if name in m:
        return name
    alt = name.replace("_", ".")
    if alt in m:
        return alt
    raise KeyError(f"unknown dataset {name!r}; available: {', '.join(sorted(m))}")


def load_dataset(name: str) -> pd.Series:
    """Load an evir dataset as a float64 :class:`pandas.Series`.

    Datasets with dates (bmw, danish, siemens, sp.raw, spto87) get a
    ``DatetimeIndex`` named ``"date"``; the Nidd datasets get a plain
    ``RangeIndex``.
    """
    key = _canonical(name)
    info = _manifest()[key]
    with resources.files(_PKG).joinpath(info["file"]).open("r", encoding="utf-8") as fh:
        df = pd.read_csv(fh, dtype=str)
    # Python's float() parses the repr()-written values exactly, independent
    # of the pandas CSV float parser.
    values = np.array([float(v) for v in df["value"]], dtype=np.float64)
    if info["has_dates"]:
        index = pd.DatetimeIndex(pd.to_datetime(df["date"], format="%Y-%m-%d"), name="date")
        return pd.Series(values, index=index, name=key)
    return pd.Series(values, name=key)
