# Differences between evip and evir 1.7-4

evip fixes evir's bugs **by default**. Where a fix changes numbers, the function
takes `legacy=True` to reproduce evir exactly. Each entry is tested: against R
output for the legacy path, and against an independent calculation for the
fixed path. Bug ids refer to `PORT_PLAN.md` §3.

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
* `legacy=True` evaluates evir's formulas literally, with R's `0^(-k) = +Inf`
  rule for a negative-zero base (`qgev(1, legacy=True)` is `+Inf` as in R).
* A non-positive scale gives NaN (evir: arbitrary values).

### Other API differences (no numerical change)

* `rgev`, `rgpd` take `random_state` (seed or `numpy.random.Generator`).
  Variates cannot match R's RNG stream; they use the same inversion method.
* `findthresh` raises `ValueError` for `ne` outside `1..n` (R returns `NA`).
* `decluster(series, run)` returns a `pandas.Series` indexed by time; gaps are
  in days for a `DatetimeIndex`. A plain array is accepted and treated as
  observed at times `0, 1, …` (R requires a `times` attribute). The
  `picture` diagnostics move to the plotting module (phase 7).

## Planned
B1 (Wald quantile CI cross term), B3–B8: see `PORT_PLAN.md` §3.
