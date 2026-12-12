---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  name: python3
  display_name: Python 3
  language: python
---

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

```{code-cell}
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import evip
from evip import plot as P

warnings.simplefilter("ignore", RuntimeWarning)   # optimiser chatter on infeasible trial points
plt.rcParams.update({"figure.figsize": (7, 4), "figure.dpi": 100})
%config InlineBackend.figure_formats = ["retina"]
pd.set_option("display.precision", 4)
```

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

$$H(x) = \exp\left\{-\left(1 + \xi\,\frac{x-\mu}{\sigma}\right)^{-1/\xi}\right\},
\qquad 1 + \xi\,\frac{x-\mu}{\sigma} > 0,$$

with location $\mu$, scale $\sigma > 0$ and **shape** $\xi$. The shape is
the important parameter:

* $\xi > 0$ (Fréchet type): heavy, power-law tail, $P(X > x) \approx c\,x^{-1/\xi}$.
  Moments of order $\ge 1/\xi$ are infinite. Financial losses, insurance claims.
* $\xi = 0$ (Gumbel type, the limit $\exp(-e^{-(x-\mu)/\sigma})$): exponentially
  decaying tail, like the normal or exponential distribution.
* $\xi < 0$ (Weibull type): a finite upper end point.

### Peaks over thresholds: the GPD

Block maxima waste data: only one value per block. The alternative keeps every
observation above a high threshold $u$. The Pickands–Balkema–de Haan theorem
says that the excesses $X - u$ given $X > u$ are approximately **generalised
Pareto (GPD)** distributed,

$$G(y) = 1 - \left(1 + \xi\,\frac{y}{\beta}\right)^{-1/\xi}, \qquad y > 0,$$

with the *same* shape $\xi$ as the GEV and a scale $\beta$ that depends on
$u$. Combined with the empirical exceedance rate $N_u/n$, this gives a model
for the whole tail:

$$P(X > x) \approx \frac{N_u}{n}\left(1 + \xi\,\frac{x-u}{\beta}\right)^{-1/\xi},
\qquad x > u.$$

From it follow the tail quantile (value at risk) $x_p$ and the expected
shortfall $E[X \mid X > x_p]$, computed in notebook 01.

+++

## The distributions

evip has R-style density, distribution, quantile and random-number functions:
`dgev pgev qgev rgev` and `dgpd pgpd qgpd rgpd`, in evir's parameterisation
(`xi`, `mu`, `sigma` for the GEV; `xi`, `mu` (threshold), `beta` for the
GPD). Here are the three GEV types and the GPD with the same shapes.

```{code-cell}
x = np.linspace(-4, 8, 600)
y = np.linspace(0, 6, 600)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
for xi, lab in [(-0.4, "ξ = -0.4 (Weibull type)"), (0.0, "ξ = 0 (Gumbel)"),
                (0.5, "ξ = 0.5 (Fréchet type)")]:
    a1.plot(x, evip.dgev(x, xi=xi), label=lab)
    a2.plot(y, evip.dgpd(y, xi=xi), label=lab)
a1.set_title("GEV densities (μ = 0, σ = 1)"); a1.legend()
a2.set_title("GPD densities (β = 1)"); a2.set_ylim(0, 1.05); a2.legend();
```

On a log scale the difference in the tails is dramatic: with $\xi = 0.5$ the
probability of exceeding 20 is about four million times larger than with
$\xi = 0$, which is why estimating $\xi$ well is the heart of every analysis.

```{code-cell}
z = np.linspace(0, 20, 400)
for xi in (-0.4, 0.0, 0.5):
    plt.semilogy(z, 1 - evip.pgpd(z, xi=xi), label=f"ξ = {xi}")
plt.ylim(1e-9, 1); plt.xlabel("x"); plt.ylabel("P(X > x)"); plt.title("GPD tails"); plt.legend();
print("P(X > 20):", {xi: float(1 - evip.pgpd(20, xi=xi)) for xi in (0.0, 0.5)})
```

## The data sets

evir's data sets ship with evip. Dated series come back as a pandas Series
with a `DatetimeIndex`.

```{code-cell}
info = pd.DataFrame({n: evip.dataset_info(n) for n in evip.list_datasets()}).T
info[["n", "first_date", "last_date", "description"]]
```

```{code-cell}
danish = evip.load_dataset("danish")
danish.head()
```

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
