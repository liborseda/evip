# Bug fixes for evir 1.7-4

To the maintainer of evir, Bernhard Pfaff.

While porting evir 1.7-4 to Python ([evip](https://github.com/liborseda/evip),
tested function by function against evir itself) I found the bugs below. Each
has a fix to evir's R code in `patches/` (one diff per fix, with an
explanation, to be applied in order) or all together in
`evir-1.7-4-fixes.diff`. They apply to evir 1.7-4 as on CRAN, and
`R CMD check` of the patched package passes with no warnings or notes.

`check_fixes.R` checks each fix against an independent calculation (the
delta method written out, brute-force profile likelihoods, the Gumbel and
exponential limits, and so on): `Rscript check_fixes.R <library>` loads evir
from that library. On evir 1.7-4 from CRAN no check passes (0 of 22; some
sections stop with an error, so fewer checks run); on the patched evir all 25
pass.

## The fixes

Before → after: evir 1.7-4 → patched, on evir's own datasets. The ids are
those of evip's list of differences
([docs/differences.md](https://github.com/liborseda/evip/blob/main/docs/differences.md)),
which has more detail on each.

| id | functions | problem | before → after | diff |
|---|---|---|---|---|
| B1 | `gpd.q(ci.type = "wald")`, `quant` | The delta-method cross term is `2 * covar * betavar * g * g'`; it should be `betahat`. Every Wald interval is wrong. | danish, u = 10, p = 0.999: standard error 32.18 → 24.86 (= √(g′Vg)) | 01 |
| B14 | `quant` | The tail probability uses the requested number of exceedances, not the number fitted when there are ties at the threshold. | `round(danish)`, 37 requested, 45 fitted: now equals `riskmeasures` on the same fit | 02 |
| B10 | `gpd(method = "pwm")` | Warning text "available forPWM". | message fixed | 03 |
| B4 | `gev`, `exindex` with calendar blocks | Blocks are keyed by `paste(year, period)`, which `tapply` sorts as strings ("90 10" < "90 9"). `gev`'s `data` come out of time order; `exindex` leaves out the wrong "first and last" blocks when estimating the block size. | daily data 25 Oct 1990 – 31 Dec 1991, monthly blocks: r = 29 → 30 | 04, 07 |
| B3 | `gev(block = k)` | A short final block is kept silently (`gumbel` warns). | now warns | 05 |
| B8 | `gev`, `gumbel`, `rlevel.gev` likelihoods | σ = 0 and points on the boundary (y = 0) are accepted: `log(0)`, division by zero. | strict inequalities | 06 |
| B5 | `hill` | Only positive data are used, but `end` is limited by `length(data)`. | `hill(-bmw, end = 1e5)`: NA rows, plot error → runs to the last positive observation | 08 |
| B12 | `hill(option = "quantile")` | Uses the number of positive observations as the sample size n. | `-bmw`, p = 0.999, k = 50: 0.0982 → 0.0784 (empirical quantile 0.0782) | 09 |
| B13 | `meplot(omit = )` | Off by one: the largest point is already dropped, so `omit = 3` drops 2 and `omit = 0` appends an NA. | drops exactly `omit` points | 10 |
| B2 | `dgev pgev qgev rgev dgpd pgpd qgpd rgpd` | ξ = 0 divides by zero (NaN); outside the support the formulas give meaningless values. | `pgev(-3, 0.5)` 0.018 → 0, `pgpd(-1, 0.5)` −3 → 0, `dgpd(-1, 0.5)` 8 → 0; ξ = 0 gives the Gumbel/exponential limits. Unchanged bit for bit inside the support for ξ ≠ 0; `rgev`/`rgpd` draw the same stream. | 11 |
| B9 | `plot.potd` | `inherits(x, "date")` tests the fit instead of `times`. | tests `times` | 12 |
| B19 | `pot` | μ starts at 0 whatever the data. | with B20: `pot(danish + 1000, threshold = 1005)` ξ = −0.558 → 0.6315, the ξ of `pot(danish, threshold = 5)` | 13 |
| B18 | `pot`, `decluster` | Span, gaps and clusters come from consecutive rows, so an unsorted `times` attribute silently changes the fit. | shuffled BMW losses: σ, μ changed → sorted by time, with a warning | 14 |
| B16 | `gpdbiv` | Series of unequal length are recycled silently; one NA stops the fit ("non-finite value supplied by optim"). | error on unequal lengths; NA pairs dropped | 15 |
| B17 | `gpdbiv`, `interpret.gpdbiv`, `plot.gpdbiv` | The Fréchet transform divides by ξ; P(X > x, Y > y) = 1 − F1 − F2 + F12 loses digits in the tails. | ξ = 0 limit; p12 = p1 + p2 − V directly | 16 |
| B21 | `gpdbiv` (`dep.func`), `interpret.gpdbiv` | `(x^(-1/α) + y^(-1/α))^α` underflows for small α. | α = 0.005: P(Y > y \| X > x), P(X > x \| Y > y) = 1.42, 3.37 → 0.42, 1 | 17 |
| B6 | `gpd.q`, `gpd.sfall` (likelihood intervals) | The profile is evaluated from the threshold to the plot's right edge and the interval read off a spline, so it is cut off at the edge and limited by the grid. | danish, u = 10, ES at 0.999: 96.6 – **394.9** (plot edge) → 96.6 – 1001.5; nidd.thresh, u = 70, q at 0.99: 218.2 – **458.6** → 217.8 – 485.7 | 18 |
| B7 | `rlevel.gev` | The profile is evaluated on the fixed grid v × (0.5, …, 4.5), each point optimised from the same start with the default tolerance. | Nidd annual maxima, 100-block level: 280.1 – 815.9 → 275.5 – 1925.3 | 19 |
| ES | `riskmeasures` | For ξ ≥ 1 the expected shortfall does not exist, but a number (often negative) is returned. | ξ = 1.2: −197.7 → Inf | 20 |
| B22 | `gev`, `gpd`, `pot` | For ξ < −0.5 the MLE is not regular (Smith 1985) and the standard errors are not valid, without comment. | now warns | 21 |
| B20, B15 | `gev`, `gumbel`, `gpd`, `pot` | Nelder–Mead's first simplex is 0.1 × the largest parameter in every direction, and `optimHess` steps by 1e-3, whatever the parameters' scales: fits depend on where the data lie and on their units, and standard errors of small parameters are wrong. | Siemens 20-day maxima + 1000: ξ = 0.101 → 0.147 (the ξ of the unshifted maxima); `pot(-bmw, 0.025)`: se(ξ) 0.032 → 0.082 | 22 |
| B11 | same | R's default tolerance (1e-8) stops short of the maximum. | danish, u = 10: ξ = 0.496806 → 0.496984 (MLE 0.496985) | 23 |

The profile-likelihood intervals (B6, B7) use a small helper,
`.profile.ci`, which brackets each endpoint and solves for it with `uniroot`;
the plots are drawn as before. The fits (B20, B15, B11) use `.optim.scaled`,
which optimises over `(par - start) / scale` (scale 1 for ξ, the starting
scale parameter for σ, β and μ) to `reltol` 1e-12 unless the caller passes
`control`.

## Changes of behaviour to be aware of

* Diffs 22 and 23 change the numbers of every maximum-likelihood fit, by
  moving them to the maximum: usually in the 4th significant digit, more for
  data far from 0 or in small units. Diffs 01 to 21 do not depend on them and
  can be taken without them, except that B19 needs B20 for its full effect (without it, ξ = 0.39 in the example).
* New warnings: B3, B18, B22. New error: B16 (unequal lengths).

## Not fixed here

* Calendar blocks (`gev`, `exindex`) convert the times with `as.POSIXlt` in
  the session's time zone. The datasets' times are midnight UTC, so in a time
  zone west of UTC every observation moves to the previous day and month,
  quarter and year boundaries shift: the results depend on where evir runs.
* `gpd` and `pot` start from moment estimates, which can put the largest
  excess beyond the upper end point (ξ0 < 0): the likelihood then starts at its
  penalty. For `pot` the start is 0/0 when ξ0 is exactly 0. The GPD and point
  process likelihoods also divide by ξ, so ξ = 0 itself cannot be evaluated.
* `gpdbiv` pairs the two series by position; series with different dates
  would need to be matched on their times.

Libor Seda
