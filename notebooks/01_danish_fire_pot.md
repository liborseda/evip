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

# 1. Peaks over thresholds: Danish fire insurance losses

The classic data set of McNeil (1997), *Estimating the tails of loss severity
distributions using extreme value theory* (ASTIN Bulletin 27): 2167 large
fire insurance losses in Denmark, 1980–1990, in million Danish kroner,
supplied by Copenhagen Re. The question an insurer or reinsurer asks: how
large can a loss get? What is the loss level exceeded with probability 0.1 %,
and what should we expect to pay when it is exceeded?

This notebook follows evir's `pot.danish` demo.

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
danish = evip.load_dataset("danish")
print(danish.describe().round(2).to_string())
ax = danish.plot(style="k|", markersize=6, title="Danish fire losses (million DKK)");
```

## 1. Is the tail heavy?

Four plots, all of the whole sample.

**Exponential QQ-plot** (`qplot`): ordered data against exponential
quantiles. An exponential tail gives a straight line; points that bend away
(a concave curve) mean a heavier tail.

```{code-cell}
P.plot_qplot(danish);
```

Strongly concave: a few losses are far larger than an exponential model
allows.

**Mean excess plot** (`meplot`): the average of $X - u$ over the
observations above $u$, against $u$. For a GPD with $\xi < 1$ the mean
excess is linear, $e(u) = (\beta + \xi u)/(1-\xi)$; an upward slope means
$\xi > 0$. The last few points rest on very few observations and are noisy.

```{code-cell}
P.plot_meplot(danish);
```

Roughly linear and increasing, especially from about 10 upwards: a GPD with
positive shape is plausible above such a threshold.

**Empirical survival function on log–log axes** (`emplot`): a power-law tail
appears as a straight line with slope $-1/\xi$.

```{code-cell}
P.plot_emplot(danish, alog="xy");
```

**Records** (`records`): if the losses are independent and identically
distributed, the number of records (losses larger than all before) after
$n$ observations grows like $1 + 1/2 + \dots + 1/n \approx \log n$. The
dashed lines are an approximate 95 % band; a record count outside it would
suggest a trend.

```{code-cell}
P.plot_records(danish)
evip.records(danish)
```

The record count stays inside the band, consistent with iid losses, so we
can treat the sample as one distribution.

**Hill plot** (`hill`): the Hill estimator of $\xi$ (or of $\alpha = 1/\xi$)
using the $k$ largest observations, for a range of $k$. The top axis shows
the corresponding threshold. One looks for a region where the estimate is
stable; with few observations (left) it is noisy, with many (right) it is
biased by the non-tail part of the data.

```{code-cell}
P.plot_hill(danish, option="xi", end=500);
```

For $k$ between about 100 and 500 the estimates settle around
$\xi \approx 0.7$. That is above the GPD estimate below
({{evip.gpd(danish, threshold=10).par_ests['xi']:.2f}}): the Hill
estimator assumes an exact Pareto tail above the threshold and is biased when
the tail is only approximately Pareto, so it is best used to see roughly where
$\xi$ lies and where estimates are stable. McNeil's threshold of 10
corresponds to {{(danish > 10).sum()}} exceedances.

## 2. Fit the GPD above u = 10

```{code-cell}
fit = evip.gpd(danish, threshold=10)
print(fit)
```

$\hat\xi \approx {{fit.par_ests['xi']:.2f}}$ means a very heavy tail: the
variance of such a distribution is borderline infinite ($\xi \ge 0.5$),
although the mean is finite. The standard error ({{fit.par_ses['xi']:.2f}}) is
large; {{fit.n_exceed}} exceedances do not pin $\xi$ down precisely.

### Diagnostics

`fit.plot(which)` gives evir's four GPD plots: the fitted excess distribution,
the tail of the underlying distribution, and the residuals
$\log(1 + \xi (x-u)/\beta)/\xi$, which are standard exponential if the
model is right (no trend in the scatter, a straight QQ-plot).

```{code-cell}
fig, axs = plt.subplots(2, 2, figsize=(11, 8))
for ax, w in zip(axs.flat, ["excess", "tail", "residuals", "qq"]):
    fit.plot(w, ax=ax); ax.set_title(w)
fig.tight_layout()
```

The model follows the data closely throughout. The tail plot (top right) is
the most useful one: points are the empirical tail probabilities of the
{{fit.n_exceed}} largest losses, the line is the fitted GPD tail extrapolated to 1.5 times the
largest loss.

## 3. Risk measures: VaR and expected shortfall

For a probability $p$ close to 1:

* the **quantile** or **value at risk** $x_p$, the loss exceeded with
  probability $1-p$;
* the **expected shortfall** $S_p = E[X \mid X > x_p]$, the average loss
  given that $x_p$ is exceeded. For a GPD tail
  $S_p = x_p/(1-\xi) + (\beta - \xi u)/(1-\xi)$, finite only for $\xi < 1$.

```{code-cell}
rm = evip.riskmeasures(fit, [0.99, 0.995, 0.999, 0.9999]).set_index("p")
rm
```

A one-in-a-thousand loss is about {{rm.loc[0.999, 'quantile']:.0f}} million DKK, and
when it happens the expected loss is about {{rm.loc[0.999, 'sfall']:.0f}} million.
Compare the empirical 0.999 quantile, which rests on the two or three largest
losses only:

```{code-cell}
print("empirical 0.999 quantile:", round(float(danish.quantile(0.999)), 2))
```

### Confidence intervals

Point estimates far out in the tail are uncertain. `gpd_q` and `gpd_sfall`
give intervals in two ways:

* **Wald**: estimate ± 1.96 standard errors (delta method). Symmetric, quick,
  and poor for tail quantiles, whose sampling distribution is strongly skewed.
* **Profile likelihood** (default): all values $x$ whose profile
  log-likelihood is within $\chi^2_{1}(0.95)/2 \approx 1.92$ of the maximum.
  Asymmetric, as it should be.

`plot_gpd_q` draws the tail plot together with the interval and the profile
likelihood curve (red, right-hand axis): the interval is where the curve is
above the dashed horizontal line.

```{code-cell}
ax, q = P.plot_gpd_q(fit, 0.999)
wald = evip.gpd_q(fit, 0.999, ci_type="wald")
pd.DataFrame({"profile likelihood": q.as_series(), "Wald": wald.as_series()}).T
```

```{code-cell}
ax, s = P.plot_gpd_sfall(fit, 0.999)
s.as_series()
```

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
bottom axis; thresholds, top axis) and plot $\hat\xi$ and $\hat x_{0.999}$
with 95 % Wald bands.

```{code-cell}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.5))
P.plot_shape(danish, ax=a1)
P.plot_quant(danish, p=0.999, ax=a2)
fig.tight_layout()
```

The shape estimate moves between about 0.4 and 0.7 for 100–500
exceedances. The 0.999 quantile varies between roughly 90 and 150 with the
threshold, a reminder that the threshold choice is itself a source of
uncertainty that the confidence intervals above do not include.

## Summary

* The Danish losses have a heavy, Pareto-type tail with
  $\xi \approx {{fit.par_ests['xi']:.1f}}$.
* Above $u = 10$ ({{fit.n_exceed}} losses) the GPD fits well.
* $\text{VaR}_{0.999} \approx {{q.estimate:.0f}}$ (profile 95 % CI
  {{q.lower:.0f}}–{{q.upper:.0f}}) and $\text{ES}_{0.999} \approx {{s.estimate:.0f}}$
  million DKK; the uncertainty is large and strongly skewed upwards.
