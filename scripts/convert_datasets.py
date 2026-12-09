"""Convert the evir R datasets (data/*.rda) into CSV files shipped with evip.

Usage:
    python -I scripts/convert_datasets.py /path/to/evir/data src/evip/data

Requires the pure-Python ``rdata`` package (no R needed).

Each evir dataset is a numeric vector. Five of them carry a ``times``
attribute of class POSIXct; every timestamp is exactly midnight UTC, so it is
written as an ISO date. Values are written with ``repr`` so the float64 values
round-trip exactly. The original order is preserved; that matters because
``pot``/``decluster`` and ``danish`` (which has repeated dates) depend on it.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import rdata

DATASETS = {
    "bmw": "Daily log returns on BMW share price, 1973-01-02 to 1996-07-23.",
    "danish": "Large Danish fire insurance claims (million DKK), 1980-01-03 to 1990-12-31. "
    "Supplied by Mette Rytgaard of Copenhagen Re.",
    "nidd.annual": "Annual maximal levels of the River Nidd, Yorkshire.",
    "nidd.thresh": "High levels of the River Nidd, Yorkshire, above a threshold of 65.",
    "siemens": "Daily log returns on Siemens share price, 1973-01-02 to 1996-07-23.",
    "sp.raw": "Daily closing values of the S&P index, 1960-01-04 to 1993-06-11.",
    "spto87": "Daily returns on the S&P index in per cent, 100*(P_t/P_{t-1} - 1), 1960-01-05 "
    "to 1987-10-16 (evir's documentation calls them log returns; they match sp.raw as "
    "simple returns).",
}


def _attr(robj, name: bytes):
    """Return the attribute ``name`` of a parsed R object, or None."""
    node = robj.attributes
    while node is not None and node.value:
        if node.tag is not None and node.tag.value.value == name:
            return node.value[0]
        node = node.value[1] if len(node.value) > 1 else None
    return None


def _classes(robj) -> list[str]:
    cls = _attr(robj, b"class")
    return [] if cls is None else [c.value.decode() for c in cls.value]


def convert(src_dir: Path, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name, description in DATASETS.items():
        parsed = rdata.parser.parse_file(src_dir / f"{name}.rda")
        top = parsed.object
        assert top.tag.value.value.decode() == name, f"unexpected object in {name}.rda"
        vec = top.value[0]
        values = np.asarray(vec.value, dtype=np.float64)

        dates = None
        times = _attr(vec, b"times")
        if times is not None:
            assert _classes(times) == ["POSIXt", "POSIXct"], _classes(times)
            secs = np.asarray(times.value, dtype=np.float64)
            assert len(secs) == len(values)
            assert np.all(secs % 86400 == 0), f"{name}: times are not whole UTC days"
            assert np.all(np.diff(secs) >= 0), f"{name}: times are not non-decreasing"
            dates = [dt.datetime.fromtimestamp(s, dt.timezone.utc).date().isoformat()
                     for s in secs]

        path = out_dir / f"{name}.csv"
        with path.open("w", newline="") as fh:
            w = csv.writer(fh, lineterminator="\n")
            if dates is None:
                w.writerow(["value"])
                w.writerows([repr(float(v))] for v in values)
            else:
                w.writerow(["date", "value"])
                w.writerows([d, repr(float(v))] for d, v in zip(dates, values))

        manifest[name] = {
            "file": path.name,
            "n": int(len(values)),
            "has_dates": dates is not None,
            "first_date": dates[0] if dates else None,
            "last_date": dates[-1] if dates else None,
            "sum": float(values.sum()),
            "sha256_values": hashlib.sha256(values.tobytes()).hexdigest(),
            "description": description,
            "source": f"evir 1.7-4 (CRAN), data/{name}.rda",
        }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    m = convert(Path(sys.argv[1]), Path(sys.argv[2]))
    for k, v in m.items():
        print(f"{k:12s} n={v['n']:5d} dates={v['has_dates']}")
