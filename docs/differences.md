# Differences between evip and evir 1.7-4

evip fixes evir's bugs **by default**. Where a fix changes numbers, the function
takes `legacy=True` to reproduce evir exactly. Each entry is tested: against R
output for the legacy path, and against an independent calculation for the
fixed path. Bug ids refer to `PORT_PLAN.md` §3.

"Exactly" means bit for bit on x86-64 Linux, where the fixtures were made (R
sums in 80-bit long double, which evip reproduces), with two sources of
last-digit differences: standard errors (numpy and R invert the Hessian with
different LAPACKs) and normal quantiles in Wald-type bounds (scipy's `norm.ppf`
and R's `qnorm` differ by a few ulps). The tests hold those to 1e-14. Where
long double is plain double (Windows, macOS on Apple silicon) the legacy
results agree with R to about 1e-5: the sums round differently, and evir's
Nelder–Mead takes a slightly different path from there.

## Implemented

### B2 — distributions: ξ = 0 and the support
`dgev pgev qgev dgpd pgpd qgpd`

* evir divides by ξ, so ξ = 0 gives NaN; evip uses the Gumbel/exponential
  limits, continuously in ξ.
* Outside the support evir's formulas give NaN or meaningless numbers (for
  example `dgpd(-1, 0.5)` is positive, `pgev` returns NaN below the lower
  endpoint). evip returns density 0 and cdf 0 or 1 there.
* Inside the support for ξ ≠ 0 the two agree; evip (via scipy) is the more
  accurate one where evir's closed forms cancel (tiny p, |ξ| near 0).
* `legacy=True` evaluates evir's formulas literally in R's arithmetic (R's
  `^`, which differs from C's `pow` for zero, negative and infinite
  arguments, and libm's `exp` and `log`), so it returns R's values bit for
  bit, NaN and Inf included (`qgev(1, legacy=True)` is `+Inf`,
  `pgev(-Inf, 0.3, legacy=True)` NaN). It is elementwise Python, about
  1.5 µs per value.
* A non-positive scale gives NaN (evir: arbitrary values).

### Optimiser: evir's estimates are only partly converged
`gpd`, `gev`, `gumbel` (and later `pot`, `gpdbiv`)

evir calls `optim()` with its defaults: Nelder–Mead, `reltol` 1.49e-8,
`maxit` 500. That stops before the optimum: for `gpd(danish, threshold = 10)`
evir gives ξ = 0.496806, while the maximum-likelihood estimate is 0.49699
(R itself with `reltol = 1e-14` agrees with evip to 1e-6).

* evip ports R's Nelder–Mead (`_optim.nmmin`) line by line.
* **Default:** run it with `reltol` 1e-13 and `maxit` 20000, restarted from its
  own solution until the value stops improving.
* **`legacy=True`:** R's defaults. This reproduces evir's estimates and
  log-likelihoods bit for bit on every reference fit.
* Standard errors (observed information) use a port of R's `optimHess` in
  both modes.
* evir passes `...` to `optim`; evip takes `control={"reltol":…, "maxit":…}`.
  Other `optim` methods are not offered.

### B8 and ξ = 0 in the likelihoods
* GEV: evir accepts σ = 0 and points on the boundary (`y = 0`, giving
  `log(0)`); evip requires σ > 0 and `y > 0`.
* GPD: evir's likelihood penalises ξ = 0 exactly (division by zero); evip
  uses the exponential likelihood there, and `log1p` for accuracy near 0.
* Gumbel: σ = 0 excluded.
* An infeasible point is `inf` (evir: the penalty `1e6`).

### B19: starting values
`pot`, `gpd`

evir starts the fits from moment estimates of the GPD of the excesses.

* `pot` puts the location μ at 0 whatever the data. Far from 0 the start is
  so poor that Nelder–Mead stops at a wrong solution while reporting
  success: `pot(danish + 1000, threshold = 1005)` gives ξ = −0.56, against
  0.63 for `pot(danish, threshold = 5)`, the same model on shifted data.
  evip starts μ where the starting ξ and β put the observed exceedance rate,
  `u - sigma0 (rate^-xi0 - 1) / xi0`.
* The moment estimate can put the largest excess beyond the upper end point
  of its GPD (ξ0 < 0), so that evir's likelihood starts at its penalty, and
  for `pot` it is undefined (0/0) when ξ0 is exactly 0: R stops ("non-finite
  value supplied by optim"). In these cases evip starts from the exponential
  fit (ξ = 0, β = mean excess).

`legacy=True` keeps evir's starting values; where they make R stop, evip
raises `ValueError`.

### B20: data far from 0 or in small units
All maximum-likelihood fits

R's Nelder–Mead steps its first simplex by 0.1 times the largest parameter in
every direction, and `optimHess` by 1e-3. Neither depends on the parameters'
own scales, so evir's fits depend on where the data lie and on their units.
For the 20-day maxima of Siemens returns (308 maxima), `gev` gives ξ = 0.147;
for the same maxima + 1000 evir gives ξ = 0.101 (and reports convergence),
and in units of 1e-3 (`1000 + maxima / 1000`) it stops at its starting
value ξ = 0.1, with NaN standard errors.

evip measures each parameter in its natural unit: 1 for ξ (and α in
`gpdbiv`), the scale parameter σ or β for σ, β and μ. The simplex is
centred on the starting point with steps of 0.1 units, each restart on the
current solution in the units there, and the Hessian step is 1e-4 units at
the optimum (B15). Profile-likelihood intervals solve for their endpoints
to a tolerance relative to the standard error. Fits and intervals are then
the same, up to the optimiser's tolerance, however the data are shifted or
scaled. `legacy=True` keeps R's simplex and step.

### B3: short final block
`gev(x, block = k)` with `len(x) % k != 0` keeps a short last block, like
evir, but now warns, as evir's `gumbel` already did. `legacy=True` keeps
`gev` silent.

### B4: calendar blocks (`"semester"`, `"quarter"`, `"month"`, `"year"`)
* evir keys blocks by the string `paste(year - 1900, period)` and `tapply`
  sorts those keys as strings, so months come out as 0, 1, 10, 11, 2, …. For
  `gev` this only changes the order of `fit$data`, not the estimates; for
  `exindex` it picks the wrong "first and last" blocks. evip uses
  chronological order; `legacy=True` reproduces the string order (C-locale
  collation).
* evir converts the dates with `as.POSIXlt` **in the R session's time zone**.
  The dataset dates are midnight UTC, so in, e.g., a US time zone every
  observation moves to the previous day and month/quarter/year boundaries
  shift. evir's results therefore depend on where it is run. evip uses the
  dates as stored; the reference fixtures are generated with `TZ=UTC`.
* evip's `gumbel` accepts calendar blocks too (evir's fails with them).

### `riskmeasures`
* The quantile is computed as `gpd_q`'s estimate: with `expm1`, accurate for
  small ξ, and with the exponential limit at ξ = 0 (evir divides by ξ).
* The expected shortfall is `inf` for ξ ≥ 1, where it does not exist (evir
  returns a meaningless, often negative, number).
* A warning is issued for `p ≤ p_less_thresh`, where the tail estimator
  extrapolates below the threshold.

### B12: `hill(option = "quantile")` uses the wrong sample size
evir keeps only the positive observations and then uses their count as `n` in
the quantile estimate `X_(k) (n (1 - p) / k)^(-xi)`. With data that contain
zeros or negatives (returns, for example) the tail probabilities are therefore
wrong. For BMW daily losses (`-bmw`), p = 0.999, k = 50: evir gives 0.0982,
evip 0.0784, and the empirical 99.9% quantile is 0.0782. evip uses the full
sample size; `legacy=True` reproduces evir. Positive-only data (e.g. `danish`)
are unaffected.

### B5: `hill` with `end` beyond the positive data
evir sizes the index by the full data length, so `end` larger than the number
of positive observations gives NaN rows, as does a `start` above it (R's
`end:start` then runs upwards). evip stops the sweep at the last positive
observation; `legacy=True` keeps evir's NaN rows.

### B13: `meplot(omit = )` off by one
evir already drops the largest distinct value (it has no excesses), then
indexes `points[1:(nl - omit)]` as if it had not. So `omit = 3` drops 2 more
points, and `omit = 0` appends a NaN point. evip drops exactly `omit` points;
`legacy=True` reproduces evir.

### B4 in `exindex`
The block size `r` for calendar blocks is the mean length of all blocks but
the "first and last". evir takes these in its string-key order (B4 above),
evip in chronological order. `legacy=True` reproduces evir. (For `bmw`
monthly blocks both give r = 22; it matters where the true first or last block
is short: for daily data from 25 Oct 1990 to the end of 1991, evir leaves out
November 1990 and October 1991 and gets r = 29 instead of 30.)

### EDA return values
evir's EDA functions draw and return (invisibly) a few vectors. evip returns
everything as data, and `evip.plot` draws it:

* `emplot` → DataFrame `x, y`.
* `meplot` → DataFrame `threshold, mean_excess`.
* `qplot` → `QPlot` with `x, y` and the least-squares line (`intercept`,
  `slope`) evir draws.
* `hill` → DataFrame `k, threshold, estimate, se, lower, upper` (evir: only
  `x, y`).
* `records` → DataFrame as evir, plus the `lower`/`upper` band evir plots.
  NaN observations are dropped (in evir a NaN ends the records).
* `exindex` → DataFrame `N, K, un, theta2, theta`, with `r`, `k` in `.attrs`.

Where evir prints "Graph may look strange !!" (`quant`, `hill(option =
"quantile")` with `p < 1 - start/n`), evip issues a `RuntimeWarning`.

The Hill estimator itself is evir's (Embrechts, Klüppelberg & Mikosch 1997,
§6.4): `mean(log X_(1..k)) - log X_(k)`. Some texts use `X_(k+1)` instead;
evip keeps evir's definition.

### B1: Wald quantile intervals (`quant`, `gpd_q(ci_type = "wald")`)
evir's delta-method variance for the quantile `u + beta g(a, xi)` uses
`2 * covar * betavar * g * g'` as the cross term where `2 * covar * betahat *
g * g'` belongs. Every Wald interval from `quant` and `gpd.q` is therefore
wrong. On `danish` (u = 10, p = 0.999) evir's standard error is 33.78 against
25.52 from the delta method (gradient' V gradient), about 32% too wide; for
other data it can also be too narrow. evip uses the correct formula, written
directly rather than after evir's division by the threshold (which also broke
for thresholds ≤ 0). `legacy=True` reproduces evir.

### B14: `quant` tail probability with ties
evir uses the *requested* number of exceedances `k` in the tail probability
`k/n`, but with ties at the threshold the fit uses more exceedances. evip uses
the actual count (as `gpd_q` and `riskmeasures` already do), so `quant` agrees
with `gpd_q(ci_type = "wald")` on the same fit. `legacy=True` reproduces evir.

### B6: profile-likelihood intervals of `gpd_q` / `gpd_sfall`
evir evaluates the profile on `like.num` points from the threshold to the
right edge of the plot (`1.5 * max(data)` for `tailplot`) and reads the
interval off a spline through them. So the interval is cut off at the plot
edge, and its resolution is limited by the grid. Examples:

| case | evir | evip |
|---|---|---|
| danish, u = 10, ES at 0.999 | 96.6 – **394.9** (= plot edge) | 96.6 – 1001.5 |
| nidd.thresh, u = 70, ES at 0.99 | 272.4 – **458.6** (= plot edge) | 271.9 – 1089.9 |
| nidd.thresh, u = 70, q at 0.99 | 218.2 – **458.6** (= plot edge) | 217.8 – 485.7 |
| danish, u = 10, q at 0.999 | 64.66 – 188.92 | 63.17 – 189.10 |

evip solves `lp(z) = max - chi2_1(conf)/2` for each endpoint (Brent's method,
profile maximised to `reltol` 1e-12 with warm starts). The tests check the
endpoints against an independent brute-force profile. `legacy=True`
reproduces evir's grid, including its BFGS optimiser (R's `vmmin`, ported
literally), `xmax` and `like_num`.

The quantile is taken of the tail of the underlying distribution by default
(`tail=True`, evir's `tailplot`); `tail=False` is the excess distribution
(the first panel of evir's `plot.gpd`). evip computes these without a plot.

### B7: `rlevel.gev` profile interval
evir profiles the return level on the fixed grid `v * (0.5, …, 4.5)`, starts
each profile optimisation from the same point `(xi, sigma) = (0.01,
sqrt(6 var)/pi)` with R's default tolerance, and reads the interval off a
spline. Some profile points end up far below the real profile. For the River
Nidd annual maxima, 100-block return level:

* evir: 280.1 – **815.9**
* evip: 275.5 – 1925.3

An independent brute-force profile (scipy, several starts) confirms that the
profile likelihood stays above the 95% cut-off up to 1925.3, so evir's
interval is far too short. The grid is also meaningless for `v ≤ 0`. evip
solves for the endpoints exactly and allows any `conf` (evir: fixed at 95%).
`legacy=True` reproduces evir.

If the estimate lies beyond the grid, evir's interval is nonsense: for
`pot(nidd.thresh, threshold = 75)` evir's `gpd.q` at 0.999 gives
(403.2, 924.7, 458.6), with the lower limit above the estimate. If no grid
point clears the cut-off, evir returns `(Inf, -Inf)`; legacy mode does the
same.

### B15: standard errors with small parameters
R's `optimHess` (used by evir for all observed-information standard errors)
differentiates with an absolute step of 1e-3. For parameters of that size or
smaller (the scale and location of daily returns, for example) the finite
differences are meaningless or step into infeasible values. Point-process fits on
returns are hit hardest:

| fit | evir se(ξ) | evip se(ξ) |
|---|---|---|
| `pot(-bmw, 0.025, run = 5)` | 0.035 | 0.089 |
| `pot(-siemens, 0.03, run = 10)` | 0.034 | 0.210 |

evip's default uses a step of 1e-4 in each parameter's natural unit (B20):
1e-4 for ξ, 1e-4 σ for σ and μ, 1e-4 β for β. A check:
the point-process likelihood factorises, so `pot`'s se(ξ) must equal `gpd`'s
on the same exceedances; evip's does, evir's is less than half of it. Fits
with parameters well above 1e-3 (`danish`, `nidd`) change only in the 4th
digit. `legacy=True` keeps R's step.

### B22: standard errors when ξ < −0.5
The maximum-likelihood estimator of the GEV and GPD is regular, with the
usual normal limit and inverse-information variance, only for ξ > −0.5
(Smith 1985, *Biometrika* 72, 67–90). For −1 < ξ < −0.5 that theory fails, and
for ξ < −1 the likelihood is unbounded near the end point. evir reports standard
errors there without comment. evip's `gev`, `gpd` (ML, observed or expected
information) and `pot` warn when the estimate is below −0.5 (a `UserWarning`:
`xi = … < -0.5: the maximum-likelihood estimator is not regular there, …`).
PWM standard errors (valid for ξ < 0.5), the `shape` and `quant` sweeps and
`legacy=True` do not warn. Bounded tails such as Beta(1, 1.5) data (ξ = −2/3)
trigger it.

### `pot`
* Fitted with the accurate optimiser (B11); ξ = 0 uses the limiting
  likelihood; points with `1 + xi (u - mu)/sigma <= 0` are infeasible (evir
  evaluates NaN there).
* Data: a Series with a `DatetimeIndex` (time unit: days), a numeric index
  (its own units), or anything else (times `1..n`, as evir). evir would read a
  numeric `times` attribute as seconds since 1970.
* As in evir, `p_less_thresh` counts all exceedances (before declustering) and
  the span is `last - first` time.
* B18: evir takes the span, the gaps and the clusters from consecutive rows, so
  an unsorted time index gives numbers that depend on the row order. evip sorts
  the series by time (stable) and warns; missing times raise `ValueError`.
  This applies with `legacy=True` too: evir's numbers for unsorted times are
  meaningless, and evir's own time series are always ordered.
* `POTFit.gaps()` and `POTFit.residuals()` give the data of evir's
  `plot.potd` diagnostics (`evip.plot.plot_pot` draws them).
* evir prints a hint to rescale data when the threshold is above 10; evip
  does not need it (B20).

### `gpdbiv` and `interpret_gpdbiv`
The model is evir's (McNeil's EVIS) and is unchanged: GPD margins, Fréchet
transform with the tail approximation `z = 1/P(Y > y)`, logistic dependence,
joint distribution `F ≈ 1 − V(z1, z2)`, censoring at the thresholds.

* **Optimiser (B11, B15).** evir uses R's BFGS with an absolute
  finite-difference step of 1e-3 for the gradient, on scale parameters of
  about 0.01. In the joint fit (`global = TRUE`) it stops short: for
  `gpdbiv(-bmw, -siemens, ne1 = 100, ne2 = 100, global = TRUE)`, evir gives
  −log L = 203.607 and ξ2 = 0.357, while the optimum is 203.590 with
  ξ2 = 0.371. evip's default finds the optimum (a bounded Brent search for
  α alone; restarted Nelder–Mead for the joint fit) and computes the
  Hessian with steps in each parameter's natural unit (B20); the standard
  errors of the margins change by 1–3 %. `method="BFGS"` or `"Nelder-Mead"`
  selects R's optimiser.
  With `global_fit=False` the margins are evip's default `gpd` fits, so the
  estimated α differs from evir's in the 5th digit (evir's margins are
  under-converged).
* **B16: pairing.** evir pairs the two series by position (dates are ignored)
  and recycles the shorter one. evip pairs Series on their common index (with
  a warning when observations are dropped), raises `ValueError` for arrays of
  unequal length, and drops pairs with a NaN.
* **B17: ξ = 0 and `p12`.** At ξ = 0 evir's transform evaluates
  `(1 + 0)^Inf = 1`; evip uses the exponential limit. `interpret_gpdbiv`
  computes `p12 = p1 + p2 − V(1/p1, 1/p2)` rather than `1 − F1 − F2 + F12`,
  avoiding cancellation (evir's value agrees to about 1e-9 relative).
* **B21: strong dependence.** evir computes `V(z1, z2) = (z1^(−1/α) +
  z2^(−1/α))^α` from the powers, which underflow to 0 for small α (nearly
  complete dependence): `p12` becomes `p1 + p2` and the conditional
  probabilities exceed 1. With `out$alpha <- 0.005` in the BMW–Siemens fit
  above, `interpret.gpdbiv(out, 0.08, 0.08)` gives P(X > x | Y > y) = 2.59.
  evip computes V on the log scale (as its likelihood already did) and keeps
  `p12` within `[0, min(p1, p2)]`: 0.628 and 1 there. The plots use the same.
* `alpha_se` with `global_fit=False` treats the margins as known, as in
  evir; it understates the uncertainty of α.
* `global` is a Python keyword: the argument is `global_fit`.
* `interpret_gpdbiv` returns a Series `p1, p2, p12, p1p2, p2_given_1,
  p1_given_2` instead of printing; `legacy=` (default: the fit's mode)
  selects evir's formulas. `GPDBivFit.margins` holds the two marginal
  `GPDFit`s.

### Plots
* Computing and drawing are separate. Every evir function that draws as a
  side effect (`meplot`, `hill`, `shape`, `quant`, `exindex`, `records`,
  `emplot`, `qplot`, `decluster(picture = TRUE)`) has a `plot_*`
  counterpart in `evip.plot` that takes the same arguments plus `ax`.
* The interactive menus of `plot.gpd`, `plot.gev`, `plot.potd` and
  `plot.gpdbiv` become a `which` argument (also on the fits' `.plot()`).
  The residuals these plots show are the fits' `residuals()` methods.
* `gpd.q` / `gpd.sfall` draw onto the last tail plot in evir; in evip
  `plot_gpd_q` / `plot_gpd_sfall` draw the tail plot and the overlay
  together and return `(ax, CIResult)`. The tail plot's evir `lastcurve`
  information is in `ax.evip_curve`.
* The profile curves drawn are evaluated on evir's grid (`like_num` points
  from the threshold to the plot edge; for `rlevel_gev`, evir's 21 multiples
  of the estimate). With the default exact intervals, these points are only
  for drawing and do not affect the interval.
* At ξ = 0 the tail plot's GEV-type location uses the limit
  `u + scale·log(1 − p)` (evir divides by ξ).
* `plot_rlevel_gev(which="data")` replaces evir's `rlevel.gev(add = TRUE)`.

### Interval results
`gpd_q`, `gpd_sfall` and `rlevel_gev` return a `CIResult` (`estimate`,
`lower`, `upper`, `conf`, `method`, `se` for Wald, `max_loglik`, and the
evaluated `profile` points for plotting). It unpacks as
`lower, estimate, upper` and `as_series()` gives evir's named vector.
`shape` and `quant` return DataFrames (evir: a matrix, returned invisibly
after plotting).

### Input checks
evir lets bad input run into R errors (`var` of one value, `optim` "cannot be
evaluated at initial parameters") or into degenerate fits that look like
results. evip raises `ValueError` with a message that says what is wrong
(`evip/_validate.py`), and warns for samples that are small but not hopeless.

| Input | evir | evip |
|---|---|---|
| fewer block maxima than parameters + 1 (`gev`: 4, `gumbel`: 3) | a degenerate fit (σ ≈ 0, no standard errors) or an R error | `ValueError` |
| fewer exceedances than parameters + 1 (`gpd`: 3, `pot`: 4; `pot` counts after declustering) | as above | `ValueError` |
| 4 to 14 block maxima (`gev`) or exceedances (`gpd`, `pot`) | a fit, often degenerate | the fit and a `SmallSampleWarning` (a `UserWarning` subclass: `warnings.simplefilter("ignore", evip.SmallSampleWarning)`); `shape` and `quant` sweeps do not warn |
| all block maxima or all exceedances equal | R error | `ValueError` |
| `±Inf` in the data | NaN likelihood, R error | `ValueError` |
| NaN in the data | dropped by `sort` in most functions; `max` makes a block's maximum NA and the fit fails | ignored; `block_maxima` ignores NaN observations and drops blocks with none, with a warning |
| a probability `p` not strictly in (0, 1) (`riskmeasures`, `quant`, `gpd_q`, `gpd_sfall`, `hill`) | NaN or ±Inf rows | `ValueError` |
| a confidence level not in (0, 1): `conf`, `ci_p`, `conf_level` (`ci` may also be 0 for "no interval", as in evir) | NaN, or an overflow | `ValueError` |
| `k_blocks <= 1` in `rlevel_gev` | `log(0)` | `ValueError` |
| fewer than 2 positive observations in `hill` | an R error (in the plot) | `ValueError` |
| an unsorted time index | meaningless numbers (B18) | sorted with a warning |
| `p` at or below `p_less_thresh` in `gpd_q`, `gpd_sfall` (`tail=True`): a quantile below the threshold | the GPD extrapolated below its threshold; the likelihood interval fails in `spline` | `ValueError` (legacy: as evir) |

The sample-size limits come from a small simulation (40 samples per size,
Gumbel and GEV data with ξ = ±0.2, exponential and Pareto data for the GPD): a
fit counts as degenerate if σ < 1e-3 times the data's standard deviation, a
standard error is not finite, or |ξ| > 3. At 3 block maxima 93-95% of GEV fits
were degenerate (68-78% at 4, 12-25% at 8, 0-3% at 15; Gumbel fits never); for
the GPD 70-78% at 3 exceedances, 17-28% at 10 and 0-12% at 15.

With `legacy=True` only the inputs that make evir fail are rejected (fewer than
2 maxima or exceedances, equal values, infinities, an unsorted index), so that
evir's numbers are reproduced whenever evir returns any, degenerate ones
included. A NaN that reaches evir's optimiser still stops the fit, with a
message that names the cause instead of R's "initial parameters".

Where evir's intervals fail, legacy mode raises `ValueError` with the reason
instead of an R error or a NaN: a likelihood interval (`gpd_q`, `gpd_sfall`)
for a threshold ≤ 0 (evir's grid is log-spaced from the threshold); no
profile grid point near the maximum (R: `spline` finds "zero non-NA
points"); a Wald interval whose variance estimate is negative or NaN (evir
divides by the threshold, so a threshold of 0 usually gives NaN). By default
an interval raises `ValueError` if the profile likelihood at the estimate is
already below the cut-off, which means the fit is not at its maximum, and
warns if the optimiser hit its iteration limit at any profile point.

### Other API differences (no numerical change)

* Data: evir documents `spto87` as daily log returns on the S&P 500. They
  are simple returns in per cent, `100 * (P_t/P_{t-1} - 1)`, matching
  `sp.raw` to 1e-14. The values are unchanged; evip's description says so.

* `rgev`, `rgpd` take `random_state` (seed or `numpy.random.Generator`).
  Variates cannot match R's RNG stream; they use the same inversion method.
* `findthresh` raises `ValueError` for `ne` outside `1..n` (R returns `NA`).
* `decluster(series, run)` returns a `pandas.Series` indexed by time; gaps are
  in days for a `DatetimeIndex`. A plain array is accepted and treated as
  observed at times `0, 1, …` (R requires a `times` attribute); NaN
  observations are dropped before the gaps are taken. The
  `picture` diagnostics are `evip.plot.plot_decluster`. An unsorted
  index is sorted by time with a warning (B18).

* What `gpd` and the other fits reject (too few exceedances, NaN, infinities, …) is
  listed under "Input checks" above.
* If the numerical Hessian cannot be computed, or is singular, evip returns
  NaN standard errors with a warning; R stops with an error.
* Fit results are dataclasses (`GPDFit`, `GEVFit`, `POTFit`, `GPDBivFit`) with
  the fields of evir's lists (`par_ests`, `par_ses`, `varcov`, `nllh_final`, …;
  dots become underscores). `par_ests`/`par_ses` are pandas Series indexed by
  parameter name.
* evir's `converged` element is R's `optim` convergence **code** (0 = success,
  1 = iteration limit, 10 = degenerate simplex), so `if fit$converged` is true
  for a *failed* fit. evip keeps the code as `fit.convergence` (`None` for
  `method="pwm"`, where no optimiser runs) and makes `fit.converged` a
  read-only `bool` (`True` for code 0, `None` when there is no code).
