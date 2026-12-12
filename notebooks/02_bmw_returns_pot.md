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

# 2. Heavy tails and clustering: BMW daily returns

Daily log returns on the BMW share, 1973–1996 (6146 trading days), as in
evir's `pot.bmw` demo. Two new issues appear compared with the insurance
losses of notebook 01:

* returns have two tails, and we care about losses, i.e. the upper tail of
  $-r$;
* extreme days **cluster** in time (volatility clustering), so exceedances
  are not independent.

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

```{code-cell}
bmw = evip.load_dataset("bmw")
loss = -bmw
ax = bmw.plot(lw=0.4, color="k", title="BMW daily log returns")
print("largest loss:", round(float(loss.max()), 4), "on", loss.idxmax().date())
```

## 1. Both tails are heavy

Mean excess plots of the gains and of the losses (absolute values of the
positive and negative returns): both increase, so both tails are heavier than
exponential.

```{code-cell}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
P.plot_meplot(bmw[bmw > 0], ax=a1); a1.set_title("gains")
P.plot_meplot(-bmw[bmw < 0], ax=a2); a2.set_title("losses")
fig.tight_layout()
```

## 2. GPD for the losses, 200 largest

Instead of a threshold we can give the number of exceedances (`nextremes`);
`findthresh` picks the threshold just below the 200th largest loss.

```{code-cell}
fit = evip.gpd(loss, nextremes=200)
print(fit)
```

```{code-cell}
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
fit.plot("tail", ax=axs[0]); fit.plot("qq", ax=axs[1])
fig.tight_layout()
```

```{code-cell}
ax, q = P.plot_gpd_q(fit, 0.999)
s = evip.gpd_sfall(fit, 0.999)
pd.DataFrame({"VaR 0.999": q.as_series(), "ES 0.999": s.as_series()}).T
```

A one-in-a-thousand-days loss (roughly once in four years) is about
{{100 * q.estimate:.1f}} %, and the average loss on such days about
{{100 * s.estimate:.1f}} %. The shape
$\hat\xi \approx {{fit.par_ests['xi']:.2f}}$ is much smaller than for the fire
losses: heavy-tailed, but all moments up to order about
{{1 / fit.par_ests['xi']:.0f}} exist.

## 3. Clustering: the extremal index

If extreme days come in clusters, the maximum of $n$ dependent observations
behaves like the maximum of $n\theta$ independent ones, where
$\theta \in (0, 1]$ is the **extremal index**; $1/\theta$ is roughly the
mean cluster size. `exindex` estimates $\theta$ by the blocks method for a
range of thresholds (here 30-day blocks).

```{code-cell}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
P.plot_exindex(bmw, 30, ax=a1); a1.set_title("gains")
P.plot_exindex(loss, 30, ax=a2); a2.set_title("losses")
fig.tight_layout()
ex = evip.exindex(loss, 30)
print("median theta (losses):", round(float(ex.theta.median()), 2))
```

$\theta \approx {{ex.theta.median():.2f}}$: extreme losses come in clusters of
about {{1 / ex.theta.median():.1f}} days on average. The GPD fit above is still
a sound estimate of the *marginal* tail (the distribution of a single day's
loss), but its standard errors assume independent exceedances and are too
small, and "once in 1000 days" events arrive in bunches.

## 4. Declustering and the point-process model

`pot` fits the **point-process** version of the POT model: exceedance times
form a Poisson process and the exceedance sizes are GPD. It is parameterised
like the GEV ($\xi, \sigma, \mu$), and $\beta = \sigma + \xi(u-\mu)$
gives the GPD scale at the threshold. With `run=30`, exceedances less than
30 days apart are treated as one cluster and only the cluster maxima are
fitted (`decluster`).

```{code-cell}
P.plot_decluster(loss[loss > evip.findthresh(loss, 200)], 30);
```

```{code-cell}
pp = evip.pot(loss, nextremes=200, run=30)
print(pp)
```

200 exceedances become {{pp.n_exceed}} clusters. Two diagnostics check the Poisson
assumption: the **gaps** between successive exceedances, scaled by the
intensity, should be standard exponential and uncorrelated.

```{code-cell}
fig, axs = plt.subplots(2, 2, figsize=(12, 8))
for ax, w in zip(axs.flat, ["points", "gaps_qq", "gaps_acf", "residuals_qq"]):
    pp.plot(w, ax=ax); ax.set_title(w)
fig.tight_layout()
```

Declustering removes every gap shorter than 30 days (about
{{30 * pp.intensity:.2f}} on the scaled axis), so the smallest gaps are missing
by construction; apart from that the gaps look roughly exponential and their
autocorrelations stay inside the bands. Compare the undeclustered process:

```{code-cell}
pp0 = evip.pot(loss, nextremes=200)
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
pp0.plot("gaps_qq", ax=axs[0]); axs[0].set_title("all exceedances")
pp.plot("gaps_qq", ax=axs[1]); axs[1].set_title("cluster maxima (run = 30)")
fig.tight_layout()
```

About {{100 * (pp0.gaps() < 0.1).mean():.0f}} % of its scaled gaps are below 0.1, against
9.5 % for an exponential distribution (clusters), and the lag-1
autocorrelation of the gaps is {{evip._rcompat.acf(pp0.gaps(), 1)[1]:.2f}},
outside the band.

The tail estimates from the cluster maxima:

```{code-cell}
pd.DataFrame({"all 200 exceedances": evip.gpd_q(pp0, 0.999).as_series(),
              f"{pp.n_exceed} cluster maxima": evip.gpd_q(pp, 0.999).as_series()}).T
```

The declustered fit has a larger shape and a wider interval: fewer, but
independent, observations. (As in evir, the exceedance probability used for
the quantile counts all exceedances before declustering, so the number is a
quantile of the daily loss distribution, fitted with the cluster maxima'
shape.)

## Summary

* Both tails of BMW returns are heavy
  ($\xi \approx {{fit.par_ests['xi']:.2f}}$ for losses).
* $\text{VaR}_{0.999} \approx {{100 * q.estimate:.1f}}\,\%$,
  $\text{ES}_{0.999} \approx {{100 * s.estimate:.1f}}\,\%$ for a daily loss.
* Extremes cluster ($\theta \approx {{ex.theta.median():.2f}}$); declustering gives independent
  cluster maxima, larger uncertainty, and a point process that passes its
  Poisson diagnostics.
