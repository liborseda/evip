"""Build and execute the guide notebooks in notebooks/.

    python scripts/build_notebooks.py            # all notebooks
    python scripts/build_notebooks.py 01 03      # only those whose name starts so

The notebooks are written from the cell lists below and executed with
nbclient, so the stored outputs always come from the current evip. Numbers
quoted in markdown are fields, ``{{expr:format}}``, evaluated in the kernel
right after the cell's place in the notebook (so after the code above it).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks"

SETUP = """\
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import evip
from evip import plot as P

warnings.simplefilter("ignore", RuntimeWarning)   # optimiser chatter on infeasible trial points
plt.rcParams.update({"figure.figsize": (7, 4), "figure.dpi": 80})
pd.set_option("display.precision", 4)"""


def md(s):
    return nbformat.v4.new_markdown_cell(s.strip("\n"))


def code(s):
    return nbformat.v4.new_code_cell(s.strip("\n"))


NOTEBOOKS: dict[str, list] = {}

# =========================================================================== 00
NOTEBOOKS["00_introduction"] = [
    md("""
# 0. Introduction: extreme value statistics with evip

**evip** is a Python port of the R package **evir** (*Extreme Values in R*),
itself Alec Stephenson's R port of Alexander McNeil's S-PLUS library **EVIS**.
It fits the two standard models of extreme value theory (EVT), block maxima
and peaks over thresholds, and turns them into the quantities risk managers,
actuaries and hydrologists need: high quantiles (value at risk), expected
shortfall, return levels and joint exceedance probabilities, with confidence
intervals.

The guides:

| notebook | topic | data |
|---|---|---|
| 00 (this one) | the theory in brief, the distributions, a map of the package | – |
| 01 | peaks over thresholds, step by step | Danish fire insurance losses |
| 02 | heavy-tailed returns, clustering, declustering, the point-process model | BMW share returns |
| 03 | block maxima, return levels, and the 1987 crash | S&P 500 |
| 04 | two variables at once: joint extremes | BMW and Siemens |
| 05 | what evip does differently from evir, and `legacy=True` | all |

Notebooks 01–04 follow evir's four demos, with explanations added.
"""),
    code(SETUP),
    md("""
## Why a separate theory for extremes?

Ordinary statistics describes the bulk of a distribution. Risk lives in the
tail: the largest insurance claim, the worst trading day, the highest flood.
Fitting a normal (or any other) distribution to all the data and reading off
its tail extrapolates from the centre, which is usually wrong in exactly the
region that matters. EVT instead models only the extreme observations, with
distributions that theory says are the right ones for them.

### Block maxima: the GEV distribution

Split the data into blocks (years, quarters, …) and keep the maximum of each.
The Fisher–Tippett–Gnedenko theorem says that, suitably normalised, block
maxima can only converge to one family, the **generalised extreme value
(GEV)** distribution

$$H(x) = \\exp\\left\\{-\\left(1 + \\xi\\,\\frac{x-\\mu}{\\sigma}\\right)^{-1/\\xi}\\right\\},
\\qquad 1 + \\xi\\,\\frac{x-\\mu}{\\sigma} > 0,$$

with location $\\mu$, scale $\\sigma > 0$ and **shape** $\\xi$. The shape is
the important parameter:

* $\\xi > 0$ (Fréchet type): heavy, power-law tail, $P(X > x) \\approx c\\,x^{-1/\\xi}$.
  Moments of order $\\ge 1/\\xi$ are infinite. Financial losses, insurance claims.
* $\\xi = 0$ (Gumbel type, the limit $\\exp(-e^{-(x-\\mu)/\\sigma})$): exponentially
  decaying tail, like the normal or exponential distribution.
* $\\xi < 0$ (Weibull type): a finite upper end point.

### Peaks over thresholds: the GPD

Block maxima waste data: only one value per block. The alternative keeps every
observation above a high threshold $u$. The Pickands–Balkema–de Haan theorem
says that the excesses $X - u$ given $X > u$ are approximately **generalised
Pareto (GPD)** distributed,

$$G(y) = 1 - \\left(1 + \\xi\\,\\frac{y}{\\beta}\\right)^{-1/\\xi}, \\qquad y > 0,$$

with the *same* shape $\\xi$ as the GEV and a scale $\\beta$ that depends on
$u$. Combined with the empirical exceedance rate $N_u/n$, this gives a model
for the whole tail:

$$P(X > x) \\approx \\frac{N_u}{n}\\left(1 + \\xi\\,\\frac{x-u}{\\beta}\\right)^{-1/\\xi},
\\qquad x > u.$$

From it follow the tail quantile (value at risk) $x_p$ and the expected
shortfall $E[X \\mid X > x_p]$, computed in notebook 01.
"""),
    md("""
## The distributions

evip has R-style density, distribution, quantile and random-number functions:
`dgev pgev qgev rgev` and `dgpd pgpd qgpd rgpd`, in evir's parameterisation
(`xi`, `mu`, `sigma` for the GEV; `xi`, `mu` (threshold), `beta` for the
GPD). Here are the three GEV types and the GPD with the same shapes.
"""),
    code("""
x = np.linspace(-4, 8, 600)
y = np.linspace(0, 6, 600)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
for xi, lab in [(-0.4, "ξ = -0.4 (Weibull type)"), (0.0, "ξ = 0 (Gumbel)"),
                (0.5, "ξ = 0.5 (Fréchet type)")]:
    a1.plot(x, evip.dgev(x, xi=xi), label=lab)
    a2.plot(y, evip.dgpd(y, xi=xi), label=lab)
a1.set_title("GEV densities (μ = 0, σ = 1)"); a1.legend()
a2.set_title("GPD densities (β = 1)"); a2.set_ylim(0, 1.05); a2.legend();
"""),
    md("""
On a log scale the difference in the tails is dramatic: with $\\xi = 0.5$ the
probability of exceeding 20 is about four million times larger than with
$\\xi = 0$, which is why estimating $\\xi$ well is the heart of every analysis.
"""),
    code("""
z = np.linspace(0, 20, 400)
for xi in (-0.4, 0.0, 0.5):
    plt.semilogy(z, 1 - evip.pgpd(z, xi=xi), label=f"ξ = {xi}")
plt.ylim(1e-9, 1); plt.xlabel("x"); plt.ylabel("P(X > x)"); plt.title("GPD tails"); plt.legend();
print("P(X > 20):", {xi: float(1 - evip.pgpd(20, xi=xi)) for xi in (0.0, 0.5)})
"""),
    md("""
## The data sets

evir's data sets ship with evip. Dated series come back as a pandas Series
with a `DatetimeIndex`.
"""),
    code("""
info = pd.DataFrame({n: evip.dataset_info(n) for n in evip.list_datasets()}).T
info[["n", "first_date", "last_date", "description"]]
"""),
    code("""
danish = evip.load_dataset("danish")
danish.head()
"""),
    md("""
## A map of the package

| task | functions |
|---|---|
| look at the tail | `emplot`, `meplot` (mean excess), `qplot` (QQ plot), `hill`, `records` |
| choose a threshold | `findthresh`, `meplot`, `hill`, `shape`, `quant` |
| peaks over thresholds | `gpd` (ML or PWM), `riskmeasures`, `gpd_q`, `gpd_sfall` |
| block maxima | `gev`, `gumbel`, `block_maxima`, `rlevel_gev` |
| clustering in time | `exindex` (extremal index), `decluster`, `pot` (point-process model) |
| two variables | `gpdbiv`, `interpret_gpdbiv` |
| plots | `evip.plot.plot_*`, `tailplot`, and `.plot(which)` on every fit |

Every computing function returns numbers (a dataclass, DataFrame or Series);
plotting is separate and needs matplotlib.

### Bug fixes and `legacy=True`

evir has bugs, some of which change results noticeably (wrong confidence
intervals, under-converged fits, wrong standard errors). evip fixes them by
default. Every affected function takes `legacy=True`, which reproduces evir
exactly, bit for bit in most cases. Notebook 05 shows the differences;
`docs/differences.md` lists them all.
"""),
]

# =========================================================================== 01
NOTEBOOKS["01_danish_fire_pot"] = [
    md("""
# 1. Peaks over thresholds: Danish fire insurance losses

The classic data set of McNeil (1997), *Estimating the tails of loss severity
distributions using extreme value theory* (ASTIN Bulletin 27): 2167 large
fire insurance losses in Denmark, 1980–1990, in million Danish kroner,
supplied by Copenhagen Re. The question an insurer or reinsurer asks: how
large can a loss get? What is the loss level exceeded with probability 0.1 %,
and what should we expect to pay when it is exceeded?

This notebook follows evir's `pot.danish` demo.
"""),
    code(SETUP),
    code("""
danish = evip.load_dataset("danish")
print(danish.describe().round(2).to_string())
ax = danish.plot(style="k|", markersize=6, title="Danish fire losses (million DKK)");
"""),
    md("""
## 1. Is the tail heavy?

Four plots, all of the whole sample.

**Exponential QQ-plot** (`qplot`): ordered data against exponential
quantiles. An exponential tail gives a straight line; points that bend away
(a concave curve) mean a heavier tail.
"""),
    code("""
P.plot_qplot(danish);
"""),
    md("""
Strongly concave: a few losses are far larger than an exponential model
allows.

**Mean excess plot** (`meplot`): the average of $X - u$ over the
observations above $u$, against $u$. For a GPD with $\\xi < 1$ the mean
excess is linear, $e(u) = (\\beta + \\xi u)/(1-\\xi)$; an upward slope means
$\\xi > 0$. The last few points rest on very few observations and are noisy.
"""),
    code("""
P.plot_meplot(danish);
"""),
    md("""
Roughly linear and increasing, especially from about 10 upwards: a GPD with
positive shape is plausible above such a threshold.

**Empirical survival function on log–log axes** (`emplot`): a power-law tail
appears as a straight line with slope $-1/\\xi$.
"""),
    code("""
P.plot_emplot(danish, alog="xy");
"""),
    md("""
**Records** (`records`): if the losses are independent and identically
distributed, the number of records (losses larger than all before) after
$n$ observations grows like $1 + 1/2 + \\dots + 1/n \\approx \\log n$. The
dashed lines are an approximate 95 % band; a record count outside it would
suggest a trend.
"""),
    code("""
P.plot_records(danish)
evip.records(danish)
"""),
    md("""
The record count stays inside the band, consistent with iid losses, so we
can treat the sample as one distribution.

**Hill plot** (`hill`): the Hill estimator of $\\xi$ (or of $\\alpha = 1/\\xi$)
using the $k$ largest observations, for a range of $k$. The top axis shows
the corresponding threshold. One looks for a region where the estimate is
stable; with few observations (left) it is noisy, with many (right) it is
biased by the non-tail part of the data.
"""),
    code("""
P.plot_hill(danish, option="xi", end=500);
"""),
    md("""
For $k$ between about 100 and 500 the estimates settle around
$\\xi \\approx 0.7$. That is above the GPD estimate below
({{evip.gpd(danish, threshold=10).par_ests['xi']:.2f}}): the Hill
estimator assumes an exact Pareto tail above the threshold and is biased when
the tail is only approximately Pareto, so it is best used to see roughly where
$\\xi$ lies and where estimates are stable. McNeil's threshold of 10
corresponds to {{(danish > 10).sum()}} exceedances.

## 2. Fit the GPD above u = 10
"""),
    code("""
fit = evip.gpd(danish, threshold=10)
print(fit)
"""),
    md("""
$\\hat\\xi \\approx {{fit.par_ests['xi']:.2f}}$ means a very heavy tail: the
variance of such a distribution is borderline infinite ($\\xi \\ge 0.5$),
although the mean is finite. The standard error ({{fit.par_ses['xi']:.2f}}) is
large; {{fit.n_exceed}} exceedances do not pin $\\xi$ down precisely.

### Diagnostics

`fit.plot(which)` gives evir's four GPD plots: the fitted excess distribution,
the tail of the underlying distribution, and the residuals
$\\log(1 + \\xi (x-u)/\\beta)/\\xi$, which are standard exponential if the
model is right (no trend in the scatter, a straight QQ-plot).
"""),
    code("""
fig, axs = plt.subplots(2, 2, figsize=(11, 8))
for ax, w in zip(axs.flat, ["excess", "tail", "residuals", "qq"]):
    fit.plot(w, ax=ax); ax.set_title(w)
fig.tight_layout()
"""),
    md("""
The model follows the data closely throughout. The tail plot (top right) is
the most useful one: points are the empirical tail probabilities of the
{{fit.n_exceed}} largest losses, the line is the fitted GPD tail extrapolated to 1.5 times the
largest loss.

## 3. Risk measures: VaR and expected shortfall

For a probability $p$ close to 1:

* the **quantile** or **value at risk** $x_p$, the loss exceeded with
  probability $1-p$;
* the **expected shortfall** $S_p = E[X \\mid X > x_p]$, the average loss
  given that $x_p$ is exceeded. For a GPD tail
  $S_p = x_p/(1-\\xi) + (\\beta - \\xi u)/(1-\\xi)$, finite only for $\\xi < 1$.
"""),
    code("""
rm = evip.riskmeasures(fit, [0.99, 0.995, 0.999, 0.9999]).set_index("p")
rm
"""),
    md("""
A one-in-a-thousand loss is about {{rm.loc[0.999, 'quantile']:.0f}} million DKK, and
when it happens the expected loss is about {{rm.loc[0.999, 'sfall']:.0f}} million.
Compare the empirical 0.999 quantile, which rests on the two or three largest
losses only:
"""),
    code("""
print("empirical 0.999 quantile:", round(float(danish.quantile(0.999)), 2))
"""),
    md("""
### Confidence intervals

Point estimates far out in the tail are uncertain. `gpd_q` and `gpd_sfall`
give intervals in two ways:

* **Wald**: estimate ± 1.96 standard errors (delta method). Symmetric, quick,
  and poor for tail quantiles, whose sampling distribution is strongly skewed.
* **Profile likelihood** (default): all values $x$ whose profile
  log-likelihood is within $\\chi^2_{1}(0.95)/2 \\approx 1.92$ of the maximum.
  Asymmetric, as it should be.

`plot_gpd_q` draws the tail plot together with the interval and the profile
likelihood curve (red, right-hand axis): the interval is where the curve is
above the dashed horizontal line.
"""),
    code("""
ax, q = P.plot_gpd_q(fit, 0.999)
wald = evip.gpd_q(fit, 0.999, ci_type="wald")
pd.DataFrame({"profile likelihood": q.as_series(), "Wald": wald.as_series()}).T
"""),
    code("""
ax, s = P.plot_gpd_sfall(fit, 0.999)
s.as_series()
"""),
    md("""
The profile interval for the 0.999 quantile is about
{{q.lower:.0f}}–{{q.upper:.0f}}: the upper end is twice the estimate, while
the Wald interval ({{wald.lower:.0f}}–{{wald.upper:.0f}}) is symmetric and too
short on the upside. For the expected shortfall the profile likelihood is so
flat to the right that the upper limit is about {{round(s.upper, -2):.0f}}
million DKK, far beyond any observed loss. That is an honest statement of how
little {{fit.n_exceed}} exceedances say about the far tail. (evir cuts this
interval at the edge of its plot, about
{{evip.gpd_sfall(fit, 0.999, legacy=True).upper:.0f}}; see notebook 05.)

## 4. How much does the threshold matter?

The threshold is a bias–variance trade-off: too low and the GPD
approximation is poor, too high and too few observations remain. `shape` and
`quant` refit the model for a range of thresholds (numbers of exceedances,
bottom axis; thresholds, top axis) and plot $\\hat\\xi$ and $\\hat x_{0.999}$
with 95 % Wald bands.
"""),
    code("""
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.5))
P.plot_shape(danish, ax=a1)
P.plot_quant(danish, p=0.999, ax=a2)
fig.tight_layout()
"""),
    md("""
The shape estimate moves between about 0.4 and 0.7 for 100–500
exceedances. The 0.999 quantile varies between roughly 90 and 150 with the
threshold, a reminder that the threshold choice is itself a source of
uncertainty that the confidence intervals above do not include.

## Summary

* The Danish losses have a heavy, Pareto-type tail with
  $\\xi \\approx {{fit.par_ests['xi']:.1f}}$.
* Above $u = 10$ ({{fit.n_exceed}} losses) the GPD fits well.
* $\\text{VaR}_{0.999} \\approx {{q.estimate:.0f}}$ (profile 95 % CI
  {{q.lower:.0f}}–{{q.upper:.0f}}) and $\\text{ES}_{0.999} \\approx {{s.estimate:.0f}}$
  million DKK; the uncertainty is large and strongly skewed upwards.
"""),
]

# =========================================================================== 02
NOTEBOOKS["02_bmw_returns_pot"] = [
    md("""
# 2. Heavy tails and clustering: BMW daily returns

Daily log returns on the BMW share, 1973–1996 (6146 trading days), as in
evir's `pot.bmw` demo. Two new issues appear compared with the insurance
losses of notebook 01:

* returns have two tails, and we care about losses, i.e. the upper tail of
  $-r$;
* extreme days **cluster** in time (volatility clustering), so exceedances
  are not independent.
"""),
    code(SETUP),
    code("""
bmw = evip.load_dataset("bmw")
loss = -bmw
ax = bmw.plot(lw=0.4, color="k", title="BMW daily log returns")
print("largest loss:", round(float(loss.max()), 4), "on", loss.idxmax().date())
"""),
    md("""
## 1. Both tails are heavy

Mean excess plots of the gains and of the losses (absolute values of the
positive and negative returns): both increase, so both tails are heavier than
exponential.
"""),
    code("""
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
P.plot_meplot(bmw[bmw > 0], ax=a1); a1.set_title("gains")
P.plot_meplot(-bmw[bmw < 0], ax=a2); a2.set_title("losses")
fig.tight_layout()
"""),
    md("""
## 2. GPD for the losses, 200 largest

Instead of a threshold we can give the number of exceedances (`nextremes`);
`findthresh` picks the threshold just below the 200th largest loss.
"""),
    code("""
fit = evip.gpd(loss, nextremes=200)
print(fit)
"""),
    code("""
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
fit.plot("tail", ax=axs[0]); fit.plot("qq", ax=axs[1])
fig.tight_layout()
"""),
    code("""
ax, q = P.plot_gpd_q(fit, 0.999)
s = evip.gpd_sfall(fit, 0.999)
pd.DataFrame({"VaR 0.999": q.as_series(), "ES 0.999": s.as_series()}).T
"""),
    md("""
A one-in-a-thousand-days loss (roughly once in four years) is about
{{100 * q.estimate:.1f}} %, and the average loss on such days about
{{100 * s.estimate:.1f}} %. The shape
$\\hat\\xi \\approx {{fit.par_ests['xi']:.2f}}$ is much smaller than for the fire
losses: heavy-tailed, but all moments up to order about
{{1 / fit.par_ests['xi']:.0f}} exist.

## 3. Clustering: the extremal index

If extreme days come in clusters, the maximum of $n$ dependent observations
behaves like the maximum of $n\\theta$ independent ones, where
$\\theta \\in (0, 1]$ is the **extremal index**; $1/\\theta$ is roughly the
mean cluster size. `exindex` estimates $\\theta$ by the blocks method for a
range of thresholds (here 30-day blocks).
"""),
    code("""
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
P.plot_exindex(bmw, 30, ax=a1); a1.set_title("gains")
P.plot_exindex(loss, 30, ax=a2); a2.set_title("losses")
fig.tight_layout()
ex = evip.exindex(loss, 30)
print("median theta (losses):", round(float(ex.theta.median()), 2))
"""),
    md("""
$\\theta \\approx {{ex.theta.median():.2f}}$: extreme losses come in clusters of
about {{1 / ex.theta.median():.1f}} days on average. The GPD fit above is still
a sound estimate of the *marginal* tail (the distribution of a single day's
loss), but its standard errors assume independent exceedances and are too
small, and "once in 1000 days" events arrive in bunches.

## 4. Declustering and the point-process model

`pot` fits the **point-process** version of the POT model: exceedance times
form a Poisson process and the exceedance sizes are GPD. It is parameterised
like the GEV ($\\xi, \\sigma, \\mu$), and $\\beta = \\sigma + \\xi(u-\\mu)$
gives the GPD scale at the threshold. With `run=30`, exceedances less than
30 days apart are treated as one cluster and only the cluster maxima are
fitted (`decluster`).
"""),
    code("""
P.plot_decluster(loss[loss > evip.findthresh(loss, 200)], 30);
"""),
    code("""
pp = evip.pot(loss, nextremes=200, run=30)
print(pp)
"""),
    md("""
200 exceedances become {{pp.n_exceed}} clusters. Two diagnostics check the Poisson
assumption: the **gaps** between successive exceedances, scaled by the
intensity, should be standard exponential and uncorrelated.
"""),
    code("""
fig, axs = plt.subplots(2, 2, figsize=(12, 8))
for ax, w in zip(axs.flat, ["points", "gaps_qq", "gaps_acf", "residuals_qq"]):
    pp.plot(w, ax=ax); ax.set_title(w)
fig.tight_layout()
"""),
    md("""
Declustering removes every gap shorter than 30 days (about
{{30 * pp.intensity:.2f}} on the scaled axis), so the smallest gaps are missing
by construction; apart from that the gaps look roughly exponential and their
autocorrelations stay inside the bands. Compare the undeclustered process:
"""),
    code("""
pp0 = evip.pot(loss, nextremes=200)
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
pp0.plot("gaps_qq", ax=axs[0]); axs[0].set_title("all exceedances")
pp.plot("gaps_qq", ax=axs[1]); axs[1].set_title("cluster maxima (run = 30)")
fig.tight_layout()
"""),
    md("""
About {{100 * (pp0.gaps() < 0.1).mean():.0f}} % of its scaled gaps are below 0.1, against
9.5 % for an exponential distribution (clusters), and the lag-1
autocorrelation of the gaps is {{evip._rcompat.acf(pp0.gaps(), 1)[1]:.2f}},
outside the band.

The tail estimates from the cluster maxima:
"""),
    code("""
pd.DataFrame({"all 200 exceedances": evip.gpd_q(pp0, 0.999).as_series(),
              f"{pp.n_exceed} cluster maxima": evip.gpd_q(pp, 0.999).as_series()}).T
"""),
    md("""
The declustered fit has a larger shape and a wider interval: fewer, but
independent, observations. (As in evir, the exceedance probability used for
the quantile counts all exceedances before declustering, so the number is a
quantile of the daily loss distribution, fitted with the cluster maxima'
shape.)

## Summary

* Both tails of BMW returns are heavy
  ($\\xi \\approx {{fit.par_ests['xi']:.2f}}$ for losses).
* $\\text{VaR}_{0.999} \\approx {{100 * q.estimate:.1f}}\\,\\%$,
  $\\text{ES}_{0.999} \\approx {{100 * s.estimate:.1f}}\\,\\%$ for a daily loss.
* Extremes cluster ($\\theta \\approx {{ex.theta.median():.2f}}$); declustering gives independent
  cluster maxima, larger uncertainty, and a point process that passes its
  Poisson diagnostics.
"""),
]

# =========================================================================== 03
NOTEBOOKS["03_sp500_block_maxima"] = [
    md("""
# 3. Block maxima, return levels and the crash of 1987

evir's `minima.sp` demo, after McNeil (1998), *On extremes and crashes*
(Risk 11). On Monday 19 October 1987 the S&P 500 fell by 20.4 % (from
282.42 to 224.84). Was such a day "impossible", or could an EVT analysis of
the data **up to the Friday before** have warned us?

`spto87` holds the daily returns in per cent, $100\\,(P_t/P_{t-1} - 1)$, from
1960 to 16 October 1987 (evir's documentation calls them log returns, but they
are simple returns, as the check below shows); `sp.raw` holds the index
levels up to 1993.
"""),
    code(SETUP),
    code("""
sp_raw = evip.load_dataset("sp.raw")
spto87 = evip.load_dataset("spto87")
loss = -spto87
fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6))
sp_raw.plot(ax=a1, color="k", lw=0.6, title="S&P 500 index")
loss.plot(ax=a2, color="k", lw=0.4, title="daily loss (%) up to 16 Oct 1987")
fig.tight_layout()
simple = (100 * (sp_raw / sp_raw.shift(1) - 1)).reindex(spto87.index)
logret = (100 * np.log(sp_raw / sp_raw.shift(1))).reindex(spto87.index)
print("spto87 = 100 x simple return:", bool(np.allclose(simple, spto87, atol=1e-10)))
print("spto87 = 100 x log return:   ", bool(np.allclose(logret, spto87, atol=1e-3)))
"""),
    md("""
## 1. Block maxima

Take the largest daily loss in each year (28 values) or each half-year
(56 values). evip groups calendar blocks in chronological order (evir sorts
them as text, see notebook 05).
"""),
    code("""
maxima, lengths = evip.block_maxima(loss, "year")
maxima = pd.Series(maxima, index=sorted(set(loss.index.year)), name="max loss")
ax = maxima.plot(style="ko", title="annual maximum daily loss (%)")
maxima.round(2).to_frame().T
"""),
    md("""
## 2. GEV fits
"""),
    code("""
year = evip.gev(loss, "year")
half = evip.gev(loss, "semester")
print(year, "\\n")
print(half)
"""),
    md("""
The annual and half-yearly fits give
$\\hat\\xi \\approx {{year.par_ests['xi']:.2f}}$ and {{half.par_ests['xi']:.2f}}: a
heavy (Fréchet-type) tail for the annual worst day. The residual plots of the annual fit should show
no trend and lie on a straight line in the exponential QQ-plot:
"""),
    code("""
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
year.plot("residuals", ax=axs[0]); year.plot("qq", ax=axs[1])
fig.tight_layout()
"""),
    md("""
Is the heavy tail real, or would the Gumbel ($\\xi = 0$) do? The two models
are nested, so twice the log-likelihood difference is approximately
$\\chi^2_1$ under the Gumbel hypothesis:
"""),
    code("""
from scipy import stats
gum = evip.gumbel(loss, "year")
lr = 2 * (gum.nllh_final - year.nllh_final)
print(f"LR = {lr:.2f}, p-value = {stats.chi2.sf(lr, 1):.3f}")
"""),
    md("""
With only {{year.n}} maxima the test has little power; the estimate and its
standard error (about {{year.par_ests['xi']:.2f}} ± {{year.par_ses['xi']:.2f}})
point to a heavy tail without proving it.

## 3. Return levels

The **k-block return level** $R_k$ is the level that the block maximum
exceeds with probability $1/k$: the worst day expected once in $k$ years for
annual blocks, $R_k = H^{-1}(1 - 1/k)$. `rlevel_gev` estimates it with a
profile-likelihood interval. A 10-year level can be estimated from annual
blocks ($k = 10$) or from half-years ($k = 20$):
"""),
    code("""
r10 = evip.rlevel_gev(year, 10)
r10h = evip.rlevel_gev(half, 20)
r50 = evip.rlevel_gev(year, 50)
pd.DataFrame({"10-year (annual blocks)": r10.as_series(),
              "10-year (half-year blocks)": r10h.as_series(),
              "50-year (annual blocks)": r50.as_series()}).T
"""),
    md("""
The two 10-year estimates agree (about {{r10.estimate:.1f}} and
{{r10h.estimate:.1f}} %). Now the 50-year level,
with its profile likelihood:
"""),
    code("""
ax, r50 = P.plot_rlevel_gev(year, 50)
"""),
    md("""
## 4. The crash

The 50-year return level is about {{r50.estimate:.1f}} %, so a 20.4 % loss is
almost three times the point estimate. But the profile-likelihood interval is
very asymmetric and reaches up to about {{r50.upper:.1f}} %: **the crash lies inside the 95 %
confidence interval** of the 50-year return level computed from data that end the
Friday before. The data could not predict the crash, but they were
compatible with it; the extrapolation is far more uncertain than the point
estimate suggests.
"""),
    code("""
crash = -100 * (sp_raw / sp_raw.shift(1) - 1)   # daily loss in %, same units as spto87
fig, ax = plt.subplots(figsize=(10, 4))
crash.loc["1980":"1988"].plot(ax=ax, color="k", lw=0.5, label="daily loss")
ax.axhline(r50.estimate, color="tab:blue", label=f"50-year level {r50.estimate:.1f} %")
ax.axhline(r50.upper, color="tab:red", ls="--", label=f"upper 95 % limit {r50.upper:.1f} %")
ax.axhline(evip.rlevel_gev(year, 50, legacy=True).upper, color="tab:orange", ls=":",
           label="upper limit as evir computes it")
ax.set_ylabel("daily loss (%)"); ax.legend(loc="upper left");
print("19 Oct 1987:", round(float(crash.max()), 1), "%")
"""),
    md("""
This conclusion depends on computing the interval correctly. evir reads it off
a fixed grid of 21 return levels and a spline; for these data the grid stops
too early and its upper limit is about
{{evip.rlevel_gev(year, 50, legacy=True).upper:.1f}} %, which would put the crash
*outside* the interval (orange line; bug B7 in `docs/differences.md`). evip
solves for the interval end points exactly.

## Summary

* Annual maxima of daily S&P losses have a heavy tail,
  $\\hat\\xi \\approx {{year.par_ests['xi']:.2f}}$.
* The 10-year return level is about {{r10.estimate:.1f}} %, consistently from
  annual and half-yearly blocks.
* The 50-year level is about {{r50.estimate:.1f}} %, with a 95 % interval up to
  about {{r50.upper:.1f}} % that contains the 20.4 % loss of 19 October 1987.
"""),
]

# =========================================================================== 04
NOTEBOOKS["04_bmw_siemens_bivariate"] = [
    md("""
# 4. Joint extremes: BMW and Siemens

Two German shares on the same trading days, 1973–1996 (evir's `bvpot` demo).
A portfolio holding both cares about the probability that **both** lose
heavily on the same day. Correlation describes the centre of the joint
distribution; joint extremes need their own model.
"""),
    code(SETUP),
    code("""
bmw, sie = -evip.load_dataset("bmw"), -evip.load_dataset("siemens")
plt.figure(figsize=(5, 5))
plt.plot(bmw, sie, "k.", ms=2)
plt.xlabel("BMW loss"); plt.ylabel("Siemens loss")
print("correlation:", round(float(np.corrcoef(bmw, sie)[0, 1]), 3))
"""),
    md("""
## The model

`gpdbiv` fits a GPD to each margin above its threshold (here the 100 largest
losses of each share) and links them with the **logistic dependence
model**: after transforming each margin to a standard (unit Fréchet) scale,
the joint distribution above the thresholds is

$$F(x, y) \\approx 1 - V(z_1, z_2), \\qquad
V(z_1, z_2) = \\left(z_1^{-1/\\alpha} + z_2^{-1/\\alpha}\\right)^{\\alpha},$$

with one dependence parameter $0 < \\alpha \\le 1$: $\\alpha = 1$ is
independence, $\\alpha \\to 0$ complete dependence. Observations below a
threshold are censored, so every day contributes to the likelihood.
"""),
    code("""
bv = evip.gpdbiv(bmw, sie, ne1=100, ne2=100)
print(bv)
"""),
    md("""
$\\hat\\alpha \\approx {{bv.alpha:.2f}}$ (standard error {{bv.alpha_se:.2f}}):
clearly dependent in the tails. Of the 100 extreme BMW days,
{{bv.delta1.sum()}} are also extreme Siemens days.
"""),
    code("""
bv.plot("data");
"""),
    md("""
## What it means: joint and conditional probabilities

`interpret_gpdbiv(fit, x, y)` turns the fit into probabilities for a given
pair of loss levels. Both shares losing more than 5 % on the same day:
"""),
    code("""
p = evip.interpret_gpdbiv(bv, 0.05, 0.05)
p
"""),
    code("""
print(f"P(both lose > 5%) = {p.p12:.5f}, i.e. about once every {1/p.p12/250:.1f} years")
print(f"under independence it would be {p.p1p2:.1e}, {p.p12/p.p1p2:.0f} times smaller")
print(f"given BMW loses > 5%, Siemens does too with probability {p.p2_given_1:.2f}")
print(f"given Siemens loses > 5%, BMW does too with probability {p.p1_given_2:.2f}")
"""),
    md("""
Treating the two shares as independent would underestimate the joint crash
probability by a factor of about {{round(p.p12 / p.p1p2, -1):.0f}}. The
conditional probabilities are asymmetric because a 5 % loss is rarer for Siemens than for BMW.

## Contour plots

The joint survival function $P(X > x, Y > y)$ above the thresholds, and the
marginal tails:
"""),
    code("""
fig, axs = plt.subplots(1, 3, figsize=(16, 4.5))
bv.plot("survival", ax=axs[0]); bv.plot("tail1", ax=axs[1]); bv.plot("tail2", ax=axs[2])
fig.tight_layout()
"""),
    md("""
## Margins estimated jointly

By default the margins are fixed at their separate GPD fits and only
$\\alpha$ is estimated; its standard error then ignores the uncertainty of
the margins. `global_fit=True` estimates all five parameters together from
the bivariate likelihood.
"""),
    code("""
bvg = evip.gpdbiv(bmw, sie, ne1=100, ne2=100, global_fit=True)
pd.DataFrame({"margins fixed": [bv.alpha, bv.alpha_se, *bv.par_ests1, *bv.par_ests2],
              "joint fit": [bvg.alpha, bvg.alpha_se, *bvg.par_ests1, *bvg.par_ests2]},
             index=["alpha", "se(alpha)", "xi1", "beta1", "xi2", "beta2"])
"""),
    code("""
pd.DataFrame({"margins fixed": evip.interpret_gpdbiv(bv, 0.05, 0.05),
              "joint fit": evip.interpret_gpdbiv(bvg, 0.05, 0.05)})
"""),
    md("""
The dependence estimate barely moves; the Siemens shape changes more, and the
probabilities change only slightly.

**Caveats.** The model treats days as independent, although extremes cluster
in time (notebook 02), and the logistic model is symmetric in the two
variables. The probabilities are best read as orders of magnitude.

## Summary

* BMW and Siemens losses are clearly dependent in the tails
  ($\\hat\\alpha \\approx {{bv.alpha:.2f}}$).
* Both losing more than 5 % on one day: probability about {{p.p12:.2g}} per day,
  roughly {{round(p.p12 / p.p1p2, -1):.0f}} times the independence value.
* Given one share loses more than 5 %, the other does too with probability
  {{min(p.p1_given_2, p.p2_given_1):.2f}}–{{max(p.p1_given_2, p.p2_given_1):.2f}}.
"""),
]

# =========================================================================== 05
NOTEBOOKS["05_evir_vs_evip"] = [
    md("""
# 5. evip and evir: what is different, and `legacy=True`

evip was built to reproduce evir exactly and then to fix it. Every function
whose results differ takes `legacy=True`; with it the results agree with
evir 1.7-4, usually to the last bit (the test suite compares against
reference values produced by R). Without it, evip fixes the problems listed
in `docs/differences.md`. This notebook shows the ones that matter most in
practice.
"""),
    code(SETUP),
    code("""
danish = evip.load_dataset("danish")
bmw = evip.load_dataset("bmw")
spto87 = evip.load_dataset("spto87")
"""),
    md("""
## Under-converged fits (B11)

evir calls R's `optim` with its default tolerance, which stops the
Nelder–Mead search before the maximum of the likelihood. evip continues to
a tight tolerance. The differences are usually in the 3rd–5th digit, larger
for flat likelihoods:
"""),
    code("""
rows = {}
for name, f in {"gev(-bmw, 'semester')": lambda **k: evip.gev(-bmw, "semester", **k),
                "gpd(danish, 10)": lambda **k: evip.gpd(danish, 10, **k),
                "pot(-bmw, 0.025, run=5)": lambda **k: evip.pot(-bmw, 0.025, run=5, **k)}.items():
    e, d = f(legacy=True), f()
    rows[name] = {"evir -logL": e.nllh_final, "evip -logL": d.nllh_final,
                  "evir xi": e.par_ests["xi"], "evip xi": d.par_ests["xi"]}
pd.DataFrame(rows).T
"""),
    md("""
## Standard errors of small parameters (B15)

R's numerical Hessian uses an absolute step of 0.001. When a parameter is of
that size, such as the scale of daily returns, the standard errors are
wrong. The point-process fit on BMW returns is the clearest case. A check:
its likelihood factorises, so its $\\text{se}(\\xi)$ must equal that of a
GPD fit to the same exceedances.
"""),
    code("""
pe, pd_ = evip.pot(-bmw, 0.025, run=5, legacy=True), evip.pot(-bmw, 0.025, run=5)
g = evip.gpd(pd_.data.to_numpy(), threshold=0.025)
pd.Series({"evir se(xi)": pe.par_ses["xi"], "evip se(xi)": pd_.par_ses["xi"],
           "gpd on the same exceedances": g.par_ses["xi"]})
"""),
    md("""
## Profile-likelihood intervals (B6, B7)

evir reads profile-likelihood intervals off a grid and a spline. For
`gpd.q`/`gpd.sfall` the grid ends at the edge of the current tail plot, so
the interval depends on the plot; for `rlevel.gev` the grid is a fixed set
of multiples of the estimate and can be too short. evip finds the end
points by root-finding.
"""),
    code("""
fit = evip.gpd(danish, 10)
year = evip.gev(-spto87, "year")
pd.DataFrame({
    "ES 0.999 danish, evir": evip.gpd_sfall(fit, 0.999, legacy=True).as_series(),
    "ES 0.999 danish, evip": evip.gpd_sfall(fit, 0.999).as_series(),
    "50-year S&P level, evir": evip.rlevel_gev(year, 50, legacy=True).as_series(),
    "50-year S&P level, evip": evip.rlevel_gev(year, 50).as_series(),
}).T
"""),
    md("""
In both cases evir's upper limit is far too low; notebook 03 shows why this
matters for the 1987 crash.

## Calendar blocks (B4)

evir labels calendar blocks with text: the year since 1900 and the month
counted from 0, so January 1973 is `"73 0"`. It then sorts the labels as
text, which puts November and December (`"73 10"`, `"73 11"`) before March
(`"73 2"`).
The block maxima are then in the wrong order (the fit itself does not depend
on the order, but the data stored with it and the residual plots do), and
the grouping depends on the computer's time zone. evip orders blocks
chronologically.
"""),
    code("""
m_evip, _ = evip.block_maxima(-bmw.loc["1973"], "month")
m_evir, _ = evip.block_maxima(-bmw.loc["1973"], "month", legacy=True)
import calendar
labels = sorted(f"73 {m}" for m in range(12))   # evir's keys, in text order
months = [calendar.month_abbr[int(k.split()[1]) + 1] for k in labels]
pd.DataFrame({"evip: month": calendar.month_abbr[1:], "evip: maximum": m_evip,
              "evir: key": labels, "evir: month": months, "evir: maximum": m_evir}).round(4)
"""),
    md("""
## Hill quantiles (B12)

`hill(option="quantile")` with negative data in the sample: evir uses the
number of positive observations where the sample size belongs, so the
estimated quantile refers to the wrong probability.
"""),
    code("""
h_evir = evip.hill(bmw, option="quantile", p=0.999, end=300, legacy=True)
h_evip = evip.hill(bmw, option="quantile", p=0.999, end=300)
pd.DataFrame({"k": h_evip.k, "evir": h_evir.estimate, "evip": h_evip.estimate}).iloc[::60]
"""),
    md("""
## The full list

The rest are smaller or affect edge cases (ξ = 0, values outside the
support, ties, unequal series lengths, warning messages). See
`docs/differences.md` for every deviation with an example, and
`PORT_PLAN.md` §3 for the bug table.

To reproduce a published evir analysis exactly, pass `legacy=True`
everywhere. For new work, use the defaults.
"""),
]


FIELD = re.compile(r"\{\{(.+?)\}\}")


def with_field_cells(cells):
    """After each markdown cell with fields, a code cell that prints their values."""
    out = []
    for c in cells:
        out.append(c)
        if c.cell_type == "markdown" and (fields := FIELD.findall(c.source)):
            values = ", ".join("f" + repr("{" + f + "}") for f in fields)
            out.append(code(f"print(__import__('json').dumps([{values}]))"))
            out[-1].metadata["fields"] = True
    return out


def fill_fields(cells):
    """Put the printed values into the markdown and drop the field cells."""
    out = []
    for c in cells:
        if c.metadata.get("fields"):
            text = "".join(o.text for o in c.outputs if o.get("name") == "stdout")
            values = iter(json.loads(text))
            out[-1].source = FIELD.sub(lambda m: next(values), out[-1].source)
        else:
            out.append(c)
    return out


def build(names):
    OUT.mkdir(exist_ok=True)
    for name in names:
        nb = nbformat.v4.new_notebook()
        nb.cells = with_field_cells(NOTEBOOKS[name])
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3",
                                     "language": "python"}
        nb.metadata["language_info"] = {"name": "python"}
        NotebookClient(nb, timeout=600, kernel_name="python3",
                       resources={"metadata": {"path": str(OUT)}}).execute()
        nb.cells = fill_fields(nb.cells)
        count = 0
        for i, c in enumerate(nb.cells):  # stable files: fixed ids, no timings, no gaps
            c.id = f"cell-{i:02d}"
            c.metadata.pop("execution", None)
            if c.cell_type == "code":
                count += 1
                c.execution_count = count
                for o in c.outputs:
                    if "execution_count" in o:
                        o.execution_count = count
        nbformat.write(nb, OUT / f"{name}.ipynb")
        print("built", name)


if __name__ == "__main__":
    pre = sys.argv[1:]
    build([n for n in NOTEBOOKS if not pre or any(n.startswith(p) for p in pre)])
