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

# 3. Block maxima, return levels and the crash of 1987

evir's `minima.sp` demo, after McNeil (1998), *On extremes and crashes*
(Risk 11). On Monday 19 October 1987 the S&P 500 fell by 20.4 % (from
282.42 to 224.84). Was such a day "impossible", or could an EVT analysis of
the data **up to the Friday before** have warned us?

`spto87` holds the daily returns in per cent, $100\,(P_t/P_{t-1} - 1)$, from
1960 to 16 October 1987 (evir's documentation calls them log returns, but they
are simple returns, as the check below shows); `sp.raw` holds the index
levels up to 1993.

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
```

## 1. Block maxima

Take the largest daily loss in each year (28 values) or each half-year
(56 values). evip groups calendar blocks in chronological order (evir sorts
them as text, see notebook 05).

```{code-cell}
maxima, lengths = evip.block_maxima(loss, "year")
maxima = pd.Series(maxima, index=sorted(set(loss.index.year)), name="max loss")
ax = maxima.plot(style="ko", title="annual maximum daily loss (%)")
maxima.round(2).to_frame().T
```

## 2. GEV fits

```{code-cell}
year = evip.gev(loss, "year")
half = evip.gev(loss, "semester")
print(year, "\n")
print(half)
```

The annual and half-yearly fits give
$\hat\xi \approx {{year.par_ests['xi']:.2f}}$ and {{half.par_ests['xi']:.2f}}: a
heavy (Fréchet-type) tail for the annual worst day. The residual plots of the annual fit should show
no trend and lie on a straight line in the exponential QQ-plot:

```{code-cell}
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
year.plot("residuals", ax=axs[0]); year.plot("qq", ax=axs[1])
fig.tight_layout()
```

Is the heavy tail real, or would the Gumbel ($\xi = 0$) do? The two models
are nested, so twice the log-likelihood difference is approximately
$\chi^2_1$ under the Gumbel hypothesis:

```{code-cell}
from scipy import stats
gum = evip.gumbel(loss, "year")
lr = 2 * (gum.nllh_final - year.nllh_final)
print(f"LR = {lr:.2f}, p-value = {stats.chi2.sf(lr, 1):.3f}")
```

With only {{year.n}} maxima the test has little power; the estimate and its
standard error (about {{year.par_ests['xi']:.2f}} ± {{year.par_ses['xi']:.2f}})
point to a heavy tail without proving it.

## 3. Return levels

The **k-block return level** $R_k$ is the level that the block maximum
exceeds with probability $1/k$: the worst day expected once in $k$ years for
annual blocks, $R_k = H^{-1}(1 - 1/k)$. `rlevel_gev` estimates it with a
profile-likelihood interval. A 10-year level can be estimated from annual
blocks ($k = 10$) or from half-years ($k = 20$):

```{code-cell}
r10 = evip.rlevel_gev(year, 10)
r10h = evip.rlevel_gev(half, 20)
r50 = evip.rlevel_gev(year, 50)
pd.DataFrame({"10-year (annual blocks)": r10.as_series(),
              "10-year (half-year blocks)": r10h.as_series(),
              "50-year (annual blocks)": r50.as_series()}).T
```

The two 10-year estimates agree (about {{r10.estimate:.1f}} and
{{r10h.estimate:.1f}} %). Now the 50-year level,
with its profile likelihood:

```{code-cell}
ax, r50 = P.plot_rlevel_gev(year, 50)
```

## 4. The crash

The 50-year return level is about {{r50.estimate:.1f}} %, so a 20.4 % loss is
almost three times the point estimate. But the profile-likelihood interval is
very asymmetric and reaches up to about {{r50.upper:.1f}} %: **the crash lies inside the 95 %
confidence interval** of the 50-year return level computed from data that end the
Friday before. The data could not predict the crash, but they were
compatible with it; the extrapolation is far more uncertain than the point
estimate suggests.

```{code-cell}
crash = -100 * (sp_raw / sp_raw.shift(1) - 1)   # daily loss in %, same units as spto87
fig, ax = plt.subplots(figsize=(10, 4))
crash.loc["1980":"1988"].plot(ax=ax, color="k", lw=0.5, label="daily loss")
ax.axhline(r50.estimate, color="tab:blue", label=f"50-year level {r50.estimate:.1f} %")
ax.axhline(r50.upper, color="tab:red", ls="--", label=f"upper 95 % limit {r50.upper:.1f} %")
ax.axhline(evip.rlevel_gev(year, 50, legacy=True).upper, color="tab:orange", ls=":",
           label="upper limit as evir computes it")
ax.set_ylabel("daily loss (%)"); ax.legend(loc="upper left");
print("19 Oct 1987:", round(float(crash.max()), 1), "%")
```

This conclusion depends on computing the interval correctly. evir reads it off
a fixed grid of 21 return levels and a spline; for these data the grid stops
too early and its upper limit is about
{{evip.rlevel_gev(year, 50, legacy=True).upper:.1f}} %, which would put the crash
*outside* the interval (orange line; bug B7 in `docs/differences.md`). evip
solves for the interval end points exactly.

## Summary

* Annual maxima of daily S&P losses have a heavy tail,
  $\hat\xi \approx {{year.par_ests['xi']:.2f}}$.
* The 10-year return level is about {{r10.estimate:.1f}} %, consistently from
  annual and half-yearly blocks.
* The 50-year level is about {{r50.estimate:.1f}} %, with a 95 % interval up to
  about {{r50.upper:.1f}} % that contains the 20.4 % loss of 19 October 1987.
