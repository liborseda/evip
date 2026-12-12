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

# 4. Joint extremes: BMW and Siemens

Two German shares on the same trading days, 1973–1996 (evir's `bvpot` demo).
A portfolio holding both cares about the probability that **both** lose
heavily on the same day. Correlation describes the centre of the joint
distribution; joint extremes need their own model.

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
bmw, sie = -evip.load_dataset("bmw"), -evip.load_dataset("siemens")
plt.figure(figsize=(5, 5))
plt.plot(bmw, sie, "k.", ms=2)
plt.xlabel("BMW loss"); plt.ylabel("Siemens loss")
print("correlation:", round(float(np.corrcoef(bmw, sie)[0, 1]), 3))
```

## The model

`gpdbiv` fits a GPD to each margin above its threshold (here the 100 largest
losses of each share) and links them with the **logistic dependence
model**: after transforming each margin to a standard (unit Fréchet) scale,
the joint distribution above the thresholds is

$$F(x, y) \approx 1 - V(z_1, z_2), \qquad
V(z_1, z_2) = \left(z_1^{-1/\alpha} + z_2^{-1/\alpha}\right)^{\alpha},$$

with one dependence parameter $0 < \alpha \le 1$: $\alpha = 1$ is
independence, $\alpha \to 0$ complete dependence. Observations below a
threshold are censored, so every day contributes to the likelihood.

```{code-cell}
bv = evip.gpdbiv(bmw, sie, ne1=100, ne2=100)
print(bv)
```

$\hat\alpha \approx {{bv.alpha:.2f}}$ (standard error {{bv.alpha_se:.2f}}):
clearly dependent in the tails. Of the 100 extreme BMW days,
{{bv.delta1.sum()}} are also extreme Siemens days.

```{code-cell}
bv.plot("data");
```

## What it means: joint and conditional probabilities

`interpret_gpdbiv(fit, x, y)` turns the fit into probabilities for a given
pair of loss levels. Both shares losing more than 5 % on the same day:

```{code-cell}
p = evip.interpret_gpdbiv(bv, 0.05, 0.05)
p
```

```{code-cell}
print(f"P(both lose > 5%) = {p.p12:.5f}, i.e. about once every {1/p.p12/250:.1f} years")
print(f"under independence it would be {p.p1p2:.1e}, {p.p12/p.p1p2:.0f} times smaller")
print(f"given BMW loses > 5%, Siemens does too with probability {p.p2_given_1:.2f}")
print(f"given Siemens loses > 5%, BMW does too with probability {p.p1_given_2:.2f}")
```

Treating the two shares as independent would underestimate the joint crash
probability by a factor of about {{round(p.p12 / p.p1p2, -1):.0f}}. The
conditional probabilities are asymmetric because a 5 % loss is rarer for Siemens than for BMW.

## Contour plots

The joint survival function $P(X > x, Y > y)$ above the thresholds, and the
marginal tails:

```{code-cell}
fig, axs = plt.subplots(1, 3, figsize=(16, 4.5))
bv.plot("survival", ax=axs[0]); bv.plot("tail1", ax=axs[1]); bv.plot("tail2", ax=axs[2])
fig.tight_layout()
```

## Margins estimated jointly

By default the margins are fixed at their separate GPD fits and only
$\alpha$ is estimated; its standard error then ignores the uncertainty of
the margins. `global_fit=True` estimates all five parameters together from
the bivariate likelihood.

```{code-cell}
bvg = evip.gpdbiv(bmw, sie, ne1=100, ne2=100, global_fit=True)
pd.DataFrame({"margins fixed": [bv.alpha, bv.alpha_se, *bv.par_ests1, *bv.par_ests2],
              "joint fit": [bvg.alpha, bvg.alpha_se, *bvg.par_ests1, *bvg.par_ests2]},
             index=["alpha", "se(alpha)", "xi1", "beta1", "xi2", "beta2"])
```

```{code-cell}
pd.DataFrame({"margins fixed": evip.interpret_gpdbiv(bv, 0.05, 0.05),
              "joint fit": evip.interpret_gpdbiv(bvg, 0.05, 0.05)})
```

The dependence estimate barely moves; the Siemens shape changes more, and the
probabilities change only slightly.

**Caveats.** The model treats days as independent, although extremes cluster
in time (notebook 02), and the logistic model is symmetric in the two
variables. The probabilities are best read as orders of magnitude.

## Summary

* BMW and Siemens losses are clearly dependent in the tails
  ($\hat\alpha \approx {{bv.alpha:.2f}}$).
* Both losing more than 5 % on one day: probability about {{p.p12:.2g}} per day,
  roughly {{round(p.p12 / p.p1p2, -1):.0f}} times the independence value.
* Given one share loses more than 5 %, the other does too with probability
  {{min(p.p1_given_2, p.p2_given_1):.2f}}–{{max(p.p1_given_2, p.p2_given_1):.2f}}.
