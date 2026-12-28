"""Snapshot of evip's results, to check that a refactor changes none of them.

    python scripts/golden.py before.json        # at the old commit
    python scripts/golden.py after.json         # at the new one
    python scripts/golden.py before.json after.json

Writes every public function's results (default and legacy) and the data drawn by
every plot, floats in hex. Compare snapshots from one machine and environment only."""

import dataclasses
import json
import sys
import warnings
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import evip
from evip import _rcompat as R
from evip import load_dataset as L
from evip import plot as P

if len(sys.argv) == 3:
    a, b = (json.loads(Path(f).read_text()) for f in sys.argv[1:])
    diff = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
    sys.exit(f"{len(diff)} of {len(a)} differ: {', '.join(diff)}" if diff else print("identical"))

warnings.simplefilter("ignore")
matplotlib.use("Agg")


def enc(o):
    if o is None or isinstance(o, (bool, str)):
        return o
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o).hex()
    if isinstance(o, np.ndarray):
        if o.dtype.kind in "fiub":
            return [enc(v) for v in o.ravel().tolist()] + [list(o.shape)]
        return [str(v) for v in o.ravel()]
    if isinstance(o, pd.Series):
        return {
            "values": enc(o.to_numpy()),
            "index": [str(i) for i in o.index],
            "name": str(o.name),
        }
    if isinstance(o, pd.DataFrame):
        return {
            "cols": list(map(str, o.columns)),
            "index": [str(i) for i in o.index],
            **{str(c): enc(o[c].to_numpy()) for c in o.columns},
            "attrs": enc(dict(o.attrs)),
        }
    if dataclasses.is_dataclass(o):
        return {f.name: enc(getattr(o, f.name)) for f in dataclasses.fields(o)}
    if isinstance(o, dict):
        return {str(k): enc(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [enc(v) for v in o]
    if hasattr(o, "__dict__"):
        return {k: enc(v) for k, v in vars(o).items()}
    return str(o)


out = {}


def rec(name, fn):
    try:
        out[name] = enc(fn())
    except Exception as e:
        out[name] = f"EXC {type(e).__name__}: {e}"


dan, bmw, sie = L("danish"), L("bmw"), L("siemens")
nidd, niddt, spraw, spto = L("nidd.annual"), L("nidd.thresh"), L("sp.raw"), L("spto87")
loss = -bmw
x = np.linspace(-3, 8, 23)
for lg in (False, True):
    t = "L" if lg else "D"
    for xi in (-0.4, 0.0, 0.3):
        rec(
            f"dist{t}{xi}",
            lambda: [
                evip.dgev(x, xi, 1, 2, legacy=lg),
                evip.pgev(x, xi, 1, 2, legacy=lg),
                evip.qgev(np.linspace(0, 1, 11), xi, 1, 2, legacy=lg),
                evip.dgpd(x, xi, 0, 2, legacy=lg),
                evip.pgpd(x, xi, 0, 2, legacy=lg),
                evip.qgpd(np.linspace(0, 1, 11), xi, 0, 2, legacy=lg),
            ],
        )
rec("rgev", lambda: [evip.rgev(5, 0.2, random_state=1), evip.rgpd(5, 0.2, random_state=2)])
rec("findthresh", lambda: [evip.findthresh(dan, 100), evip.findthresh(bmw, [10, 50])])
rec("decluster", lambda: evip.decluster(loss[loss > 0.03], run=5))
for lg in (False, True):
    t = "L" if lg else "D"
    rec(
        f"bm{t}",
        lambda: [evip.block_maxima(bmw, "month", legacy=lg), evip.block_maxima(dan, 50, legacy=lg)],
    )
    rec(f"meplot{t}", lambda: evip.meplot(dan, legacy=lg))
    rec(f"qplot{t}", lambda: evip.qplot(dan, xi=0.3, threshold=10, legacy=lg))
    for opt in ("alpha", "xi", "quantile"):
        rec(
            f"hill{t}{opt}",
            lambda: evip.hill(
                loss, option=opt, p=0.999 if opt == "quantile" else None, end=300, legacy=lg
            ),
        )
    rec(
        f"exindex{t}",
        lambda: [evip.exindex(loss, "quarter", legacy=lg), evip.exindex(loss, 100, legacy=lg)],
    )
    rec(
        f"gpd{t}",
        lambda: [
            evip.gpd(dan, threshold=10, legacy=lg),
            evip.gpd(dan, nextremes=200, information="expected", legacy=lg),
            evip.gpd(loss, nextremes=150, legacy=lg),
        ],
    )
    rec(
        f"gev{t}",
        lambda: [
            evip.gev(nidd, legacy=lg),
            evip.gev(bmw, block="semester", legacy=lg),
            evip.gumbel(nidd, legacy=lg),
            evip.gev(spraw, block="year", legacy=lg),
        ],
    )
    g = evip.gev(nidd, legacy=lg)
    rec(
        f"rlevel{t}",
        lambda: [evip.rlevel_gev(g, 20, legacy=lg), evip.rlevel_gev(g, 100, conf=0.9, legacy=lg)],
    )
    f = evip.gpd(dan, threshold=10, legacy=lg)
    rec(f"riskm{t}", lambda: evip.riskmeasures(f, [0.99, 0.999]))
    rec(f"shape{t}", lambda: evip.shape(dan, models=8, start=20, end=300, legacy=lg))
    rec(f"quant{t}", lambda: evip.quant(dan, p=0.999, models=8, start=20, end=300, legacy=lg))
    rec(
        f"gpdq{t}",
        lambda: [
            evip.gpd_q(f, 0.999, legacy=lg),
            evip.gpd_q(f, 0.99, ci_type="wald", legacy=lg),
            evip.gpd_q(f, 0.9, tail=False, legacy=lg),
        ],
    )
    rec(
        f"sfall{t}",
        lambda: [evip.gpd_sfall(f, 0.999, legacy=lg), evip.gpd_sfall(f, 0.99, legacy=lg)],
    )
    pp = evip.pot(loss, nextremes=200, run=30, legacy=lg)
    rec(
        f"pot{t}",
        lambda: [pp, pp.gaps(), pp.residuals(), evip.pot(loss, threshold=0.025, legacy=lg)],
    )
    rec(
        f"potq{t}", lambda: [evip.gpd_q(pp, 0.999, legacy=lg), evip.gpd_sfall(pp, 0.999, legacy=lg)]
    )
    bv = evip.gpdbiv(-bmw, -sie, ne1=100, ne2=100, legacy=lg)
    rec(f"gpdbiv{t}", lambda: [bv, evip.interpret_gpdbiv(bv, 0.05, 0.05)])
    rec(
        f"gpdbivG{t}", lambda: evip.gpdbiv(-bmw, -sie, ne1=100, ne2=100, global_fit=True, legacy=lg)
    )
rec("emplot", lambda: evip.emplot(dan))
rec("records", lambda: evip.records(dan))
rec(
    "rcompat",
    lambda: [
        R.ppoints(7),
        R.ppoints(12),
        R.seq_length(0, 1, 7),
        R.r_mean(dan.to_numpy()),
        R.r_var(dan.to_numpy()),
        R.spline([1, 2, 2, 3, 4, 6], [1, 4, 5, 9, 16, 36], n=20),
        R.lowess(np.arange(30.0), np.sin(np.arange(30.0))),
        R.acf(loss.to_numpy()[:500], 10),
        R.optimhess(lambda p: (p[0] - 1) ** 2 + p[0] * p[1] + 3 * p[1] ** 4, [0.5, 0.7]),
    ],
)


def figdata(fig):
    fig.canvas.draw()
    axes = []
    for ax in fig.axes:
        d = {
            "lines": [enc(line.get_xydata()) for line in ax.get_lines()],
            "coll": [enc(np.asarray(c.get_offsets())) for c in ax.collections],
            "paths": [[enc(p.vertices) for p in c.get_paths()] for c in ax.collections],
            "texts": [t.get_text() for t in ax.texts],
            "labels": [
                ax.get_xlabel(),
                ax.get_ylabel(),
                ax.get_title(),
                ax.get_xscale(),
                ax.get_yscale(),
            ],
            "lims": enc([*ax.get_xlim(), *ax.get_ylim()]),
            "xt": [t.get_text() for t in ax.get_xticklabels()],
            "yt": [t.get_text() for t in ax.get_yticklabels()],
        }
        axes.append(d)
    plt.close(fig)
    return axes


def recplot(name, fn):
    try:
        r = fn()
        ax = r[0] if isinstance(r, tuple) else r
        fig = (
            ax.figure
            if hasattr(ax, "figure") and not isinstance(ax, matplotlib.figure.Figure)
            else ax
        )
        out["plot:" + name] = figdata(fig)
    except Exception as e:
        out["plot:" + name] = f"EXC {type(e).__name__}: {e}"


f = evip.gpd(dan, threshold=10)
g = evip.gev(nidd)
pp = evip.pot(loss, nextremes=200, run=30)
bv = evip.gpdbiv(-bmw, -sie, ne1=100, ne2=100)
recplot("emplot", lambda: P.plot_emplot(dan))
recplot("meplot", lambda: P.plot_meplot(dan))
recplot("qplot", lambda: P.plot_qplot(dan, xi=0.3, threshold=10))
recplot("hill", lambda: P.plot_hill(loss, end=300))
recplot("shape", lambda: P.plot_shape(dan, models=8, start=20, end=300))
recplot("quant", lambda: P.plot_quant(dan, p=0.999, models=8, start=20, end=300))
recplot("exindex", lambda: P.plot_exindex(loss, "quarter"))
recplot("records", lambda: P.plot_records(dan))
recplot("acf", lambda: P.plot_acf(loss.to_numpy()[:500]))
recplot("decluster", lambda: P.plot_decluster(loss[loss > 0.03], run=5))
for w in ("excess", "tail", "residuals", "qq"):
    recplot("gpd" + w, lambda: P.plot_gpd(f, w))
recplot("tailplot", lambda: P.tailplot(f))
recplot("gpdq", lambda: P.plot_gpd_q(f, 0.999))
recplot("gpdsfall", lambda: P.plot_gpd_sfall(f, 0.999))
for w in ("residuals", "qq"):
    recplot("gev" + w, lambda: P.plot_gev(g, w))
for w in ("profile", "data"):
    recplot("rlevel" + w, lambda: P.plot_rlevel_gev(g, 20, which=w))
for w in P._POT_WHICH:
    recplot("pot" + w, lambda: P.plot_pot(pp, w))
for w in ("data", "joint", "survival", "tail1", "tail2"):
    recplot("gpdbiv" + w, lambda: P.plot_gpdbiv(bv, w))
Path(sys.argv[1]).write_text(json.dumps(out))
print(len(out), "entries;", sum(str(v).startswith("EXC") for v in out.values()), "exceptions")
