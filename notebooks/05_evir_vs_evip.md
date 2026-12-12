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

# 5. evip and evir: what is different, and `legacy=True`

evip was built to reproduce evir exactly and then to fix it. Every function
whose results differ takes `legacy=True`; with it the results agree with
evir 1.7-4, usually to the last bit (the test suite compares against
reference values produced by R). Without it, evip fixes the problems listed
in `docs/differences.md`. This notebook shows the ones that matter most in
practice.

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
bmw = evip.load_dataset("bmw")
spto87 = evip.load_dataset("spto87")
```

## Under-converged fits (B11)

evir calls R's `optim` with its default tolerance, which stops the
Nelder–Mead search before the maximum of the likelihood. evip continues to
a tight tolerance. The differences are usually in the 3rd–5th digit, larger
for flat likelihoods:

```{code-cell}
rows = {}
for name, f in {"gev(-bmw, 'semester')": lambda **k: evip.gev(-bmw, "semester", **k),
                "gpd(danish, 10)": lambda **k: evip.gpd(danish, 10, **k),
                "pot(-bmw, 0.025, run=5)": lambda **k: evip.pot(-bmw, 0.025, run=5, **k)}.items():
    e, d = f(legacy=True), f()
    rows[name] = {"evir -logL": e.nllh_final, "evip -logL": d.nllh_final,
                  "evir xi": e.par_ests["xi"], "evip xi": d.par_ests["xi"]}
pd.DataFrame(rows).T
```

## Standard errors of small parameters (B15)

R's numerical Hessian uses an absolute step of 0.001. When a parameter is of
that size, such as the scale of daily returns, the standard errors are
wrong. The point-process fit on BMW returns is the clearest case. A check:
its likelihood factorises, so its $\text{se}(\xi)$ must equal that of a
GPD fit to the same exceedances.

```{code-cell}
pe, pd_ = evip.pot(-bmw, 0.025, run=5, legacy=True), evip.pot(-bmw, 0.025, run=5)
g = evip.gpd(pd_.data.to_numpy(), threshold=0.025)
pd.Series({"evir se(xi)": pe.par_ses["xi"], "evip se(xi)": pd_.par_ses["xi"],
           "gpd on the same exceedances": g.par_ses["xi"]})
```

## Profile-likelihood intervals (B6, B7)

evir reads profile-likelihood intervals off a grid and a spline. For
`gpd.q`/`gpd.sfall` the grid ends at the edge of the current tail plot, so
the interval depends on the plot; for `rlevel.gev` the grid is a fixed set
of multiples of the estimate and can be too short. evip finds the end
points by root-finding.

```{code-cell}
fit = evip.gpd(danish, 10)
year = evip.gev(-spto87, "year")
pd.DataFrame({
    "ES 0.999 danish, evir": evip.gpd_sfall(fit, 0.999, legacy=True).as_series(),
    "ES 0.999 danish, evip": evip.gpd_sfall(fit, 0.999).as_series(),
    "50-year S&P level, evir": evip.rlevel_gev(year, 50, legacy=True).as_series(),
    "50-year S&P level, evip": evip.rlevel_gev(year, 50).as_series(),
}).T
```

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

```{code-cell}
m_evip, _ = evip.block_maxima(-bmw.loc["1973"], "month")
m_evir, _ = evip.block_maxima(-bmw.loc["1973"], "month", legacy=True)
import calendar
labels = sorted(f"73 {m}" for m in range(12))   # evir's keys, in text order
months = [calendar.month_abbr[int(k.split()[1]) + 1] for k in labels]
pd.DataFrame({"evip: month": calendar.month_abbr[1:], "evip: maximum": m_evip,
              "evir: key": labels, "evir: month": months, "evir: maximum": m_evir}).round(4)
```

## Hill quantiles (B12)

`hill(option="quantile")` with negative data in the sample: evir uses the
number of positive observations where the sample size belongs, so the
estimated quantile refers to the wrong probability.

```{code-cell}
h_evir = evip.hill(bmw, option="quantile", p=0.999, end=300, legacy=True)
h_evip = evip.hill(bmw, option="quantile", p=0.999, end=300)
pd.DataFrame({"k": h_evip.k, "evir": h_evir.estimate, "evip": h_evip.estimate}).iloc[::60]
```

## The full list

The rest are smaller or affect edge cases (ξ = 0, values outside the
support, ties, unequal series lengths, warning messages). See
`docs/differences.md` for every deviation with an example, and
`PORT_PLAN.md` §3 for the bug table.

To reproduce a published evir analysis exactly, pass `legacy=True`
everywhere. For new work, use the defaults.
