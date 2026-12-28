# evip

[![CI](https://github.com/liborseda/evip/actions/workflows/ci.yml/badge.svg)](https://github.com/liborseda/evip/actions/workflows/ci.yml)

A Python port of the R package **evir** (*Extreme Values in R*, v1.7-4).
evir is Alec Stephenson's R port of Alexander McNeil's S-PLUS library **EVIS**,
later maintained by Bernhard Pfaff. Licensed GPL-2.0-or-later, like the original.

Status: the port is complete: every evir function and dataset, evir's plots
(`evip.plot`, matplotlib) and [guides](#documentation). [`PORT_PLAN.md`](https://github.com/liborseda/evip/blob/main/PORT_PLAN.md)
records how it was planned.

Known evir bugs are fixed by default; functions whose numbers differ from evir
accept `legacy=True`. See [`docs/differences.md`](https://github.com/liborseda/evip/blob/main/docs/differences.md).
Unusable input (too few observations, probabilities outside (0, 1), …) raises a
`ValueError` that says why, and small samples give an `evip.SmallSampleWarning`.

## Installation

```bash
pip install evip            # numpy, scipy and pandas
pip install "evip[plot]"    # with matplotlib, for evip.plot
```

Python 3.10 or newer.

## Usage

```python
from evip import load_dataset, list_datasets
danish = load_dataset("danish")   # pandas Series, DatetimeIndex "date"

from evip import pgpd, qgev, findthresh, decluster
u = findthresh(danish, 100)                 # threshold with ~100 exceedances
clusters = decluster(danish[danish > u], run=5)   # runs declustering, gaps in days
qgev(0.99, xi=0.0, mu=10, sigma=2)          # xi = 0 (Gumbel) works

from evip import gpd, riskmeasures, gev
fit = gpd(danish, threshold=10)              # ML fit to the excesses over 10
print(fit)                                   # xi = 0.497 (0.136), beta = 6.98 (1.11)
riskmeasures(fit, [0.99, 0.999])             # VaR and expected shortfall
gev(load_dataset("bmw"), block="semester")   # block maxima by calendar period

from evip import meplot, hill, exindex
meplot(danish)                               # mean excess vs threshold
hill(danish, option="xi", end=500)           # Hill estimates of xi for k = 500..15
exindex(-load_dataset("bmw"), "quarter")     # extremal index (clustering of extremes)

from evip import gpd_q, gpd_sfall, rlevel_gev
gpd_q(fit, 0.999)                            # 99.9% quantile, profile-likelihood CI
gpd_sfall(fit, 0.999)                        # expected shortfall with CI
rlevel_gev(gev(load_dataset("nidd.annual")), k_blocks=100)  # 100-year level

from evip import gpdbiv, interpret_gpdbiv
bv = gpdbiv(-load_dataset("bmw"), -load_dataset("siemens"), ne1=100, ne2=100)
interpret_gpdbiv(bv, 0.05, 0.05)            # joint and conditional crash probabilities
```

Plots (need `pip install "evip[plot]"`, i.e. matplotlib):

```python
from evip import plot as P, pot
P.plot_meplot(danish)                        # mean excess plot
P.plot_hill(danish, option="xi")             # Hill plot with thresholds on the top axis
P.plot_shape(danish)                         # xi against the number of exceedances
fit.plot("tail")                             # GPD tail plot (or "excess", "residuals", "qq")
ax, ci = P.plot_gpd_q(fit, 0.999)            # tail plot + VaR with its profile likelihood
P.plot_gpd_sfall(fit, 0.999)                 # ... expected shortfall
pot(-load_dataset("bmw"), 0.025, run=5).plot("gaps_qq")  # point-process diagnostics
bv.plot("survival")                          # contours of P(X > x, Y > y)
```

![All evip plots](https://raw.githubusercontent.com/liborseda/evip/main/docs/images/gallery.png)

| dataset | n | dates | content |
|---|---|---|---|
| `bmw` | 6146 | 1973-01-02 – 1996-07-23 | BMW daily log returns |
| `danish` | 2167 | 1980-01-03 – 1990-12-31 | Danish fire insurance losses |
| `nidd.annual` | 35 | – | River Nidd annual maxima |
| `nidd.thresh` | 154 | – | River Nidd levels above 65 |
| `siemens` | 6146 | 1973-01-02 – 1996-07-23 | Siemens daily log returns |
| `sp.raw` | 8415 | 1960-01-04 – 1993-06-11 | S&P 500 daily closes |
| `spto87` | 6985 | 1960-01-05 – 1987-10-16 | S&P 500 daily returns in % (simple returns; evir says log returns) |

## Documentation

[liborseda.github.io/evip](https://liborseda.github.io/evip/): the guides
with their outputs, the API reference and the differences from evir.

| guide | topic |
|---|---|
| [0. Introduction](https://liborseda.github.io/evip/guides/00_introduction.html) | EVT in brief, GEV and GPD, the data sets, a map of the package |
| [1. Danish fire losses](https://liborseda.github.io/evip/guides/01_danish_fire_pot.html) | peaks over thresholds step by step: tail diagnostics, GPD fit, VaR and expected shortfall with profile-likelihood intervals, threshold sensitivity |
| [2. BMW returns](https://liborseda.github.io/evip/guides/02_bmw_returns_pot.html) | heavy-tailed returns, clustering (extremal index), declustering, the point-process model |
| [3. S&P 500 and the 1987 crash](https://liborseda.github.io/evip/guides/03_sp500_block_maxima.html) | block maxima, GEV and Gumbel, return levels |
| [4. BMW and Siemens](https://liborseda.github.io/evip/guides/04_bmw_siemens_bivariate.html) | joint extremes with the bivariate logistic model |
| [5. evir vs evip](https://liborseda.github.io/evip/guides/05_evir_vs_evip.html) | the bugs evip fixes, and `legacy=True` |

The guides' sources are MyST notebooks in
[`notebooks/`](https://github.com/liborseda/evip/tree/main/notebooks) (open
them in Jupyter with jupytext). To build the site (`pip install -e ".[docs]"`):

```bash
python scripts/build_notebooks.py               # execute the guides into docs/guides
sphinx-build -W docs docs/_build/html
```

## Development

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/pytest
.venv/bin/ruff check src tests scripts
.venv/bin/mypy
```

The legacy tests compare with R bit for bit on x86-64 Linux, the platform the
fixtures were made on, and to 1e-5 elsewhere (`tests/conftest.py`).
`scripts/make_gallery.py docs/images` redraws the plot gallery above.

CI (`.github/workflows/ci.yml`) builds the wheel and runs the tests against it
on Linux with Python 3.10 and the oldest supported numpy, scipy, pandas and
matplotlib, and with Python 3.15 and the latest on Linux, macOS and Windows;
on Linux it also runs ruff and mypy. `.github/workflows/docs.yml` executes the
guides, builds the site and publishes it on GitHub Pages.

Reference outputs come from R itself: `tests/reference/generate_reference.R`
(needs R and evir 1.7-4) writes the fixtures in `tests/reference/fixtures/`,
which are committed, so the tests need no R.

[`upstream/evir/`](https://github.com/liborseda/evip/tree/main/upstream/evir)
has the fixes as patches to evir's own R code, with a report for its
maintainer and a script that checks each fix.

The datasets were produced by `scripts/convert_datasets.py` from evir's
`data/*.rda`, and the tests check them bit-for-bit against a dump made by R
itself (`tests/reference/dump_datasets.R`).

[`MAINTAINING.md`](https://github.com/liborseda/evip/blob/main/MAINTAINING.md)
covers releases, the settings kept outside git and backups.

## Acknowledgments

evip is a translation; the methods, the functions and the datasets come from
the packages it ports:

- **EVIS** (Extreme Values in S-PLUS), Alexander McNeil's library for extreme
  value analysis in insurance and finance. evir's demos, and the guides here,
  follow his studies of fire insurance losses (McNeil 1997, *ASTIN Bulletin*
  27) and of the 1987 crash (McNeil 1998, *Risk* 11).
- **evir** (Extreme Values in R), Alec Stephenson's R port of EVIS, maintained
  by Bernhard Pfaff, with contributions by Eric Zivot. evip follows evir 1.7-4
  function by function, ships its datasets and is tested against it.
- **R**: to reproduce evir's numbers exactly (`legacy=True`), evip translates
  the parts of R that evir relies on (`optim`'s Nelder–Mead and BFGS,
  `optimHess`, `spline`, `lowess`), copyright The R Core Team.

[`NOTICE`](https://github.com/liborseda/evip/blob/main/NOTICE) has the
details.
