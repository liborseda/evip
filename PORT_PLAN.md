# evip: port plan

> Historical: the plan the port followed; all of it is done. For the current
> state see the README, `docs/differences.md` (every deviation from evir) and
> `CLAUDE.md` (how the code is organised).

Port of **evir 1.7-4** (CRAN, 2018-03-20) to Python. evir is the R port of
version 3 of McNeil's S-PLUS library EVIS; the original EVIS source is not
available, so evir is the reference implementation.

* Source: `cran/evir` on GitHub (one commit per release, 1.2 → 1.7-4), cloned
  at `/home/user/cran/evir`. It is pure R with no compiled code: 7 files, 1,469 lines,
  34 help pages, 4 demos, 7 datasets.
* Licence: GPL (>= 2). evip is a derived work and stays **GPL-2.0-or-later**,
  crediting McNeil (EVIS), Stephenson (R port), Pfaff (maintainer) and Zivot.
* R 4.3.3 + evir 1.7-4 can be installed in this container (`apt-get install
  r-base-core`, `R CMD INSTALL <clone>`), so tests can use **real R output**
  as reference.

## 1. Inventory: R → Python

`compute` = numerical core; `plot` = matplotlib layer (optional extra).
Phases are in §4.

| R function (file) | Python | Kind | Phase | Notes |
|---|---|---|---|---|
| `dgev pgev qgev rgev` (gevgpd.R) | `distributions.dgev …` | compute | 1 | evir sign convention ξ (scipy `genextreme` uses c = −ξ) |
| `dgpd pgpd qgpd rgpd` (gevgpd.R) | `distributions.dgpd …` | compute | 1 | scipy `genpareto` c = ξ, same sign |
| `findthresh` (second.R) | `utils.findthresh` | compute | 1 | vectorised over `ne`; tie handling must match |
| `decluster` (second.R) | `utils.decluster` | compute + plot | 1 | runs on a dated Series; gaps in days |
| `gpd` (pot.R) | `tails.gpd` → `GPDFit` | compute | 2 | ML (observed/expected info) and PWM |
| `riskmeasures` (pot.R) | `tails.riskmeasures` | compute | 2 | VaR + expected shortfall table |
| `gev`, `gumbel` (bmax.R) | `bmax.gev`, `bmax.gumbel` → `GEVFit` | compute | 2 | numeric or calendar blocks |
| `emplot` (eda.R) | `eda.emplot` | compute + plot | 3 | |
| `meplot` (eda.R) | `eda.meplot` | compute + plot | 3 | custom tie-aware ranks |
| `qplot` (eda.R) | `eda.qplot` | compute + plot | 3 | exp/GPD QQ + LS line |
| `hill` (eda.R) | `eda.hill` | compute + plot | 3 | alpha / xi / quantile options |
| `records` (eda.R) | `eda.records` | compute + plot | 3 | returns DataFrame |
| `exindex` (eda.R) | `eda.exindex` | compute + plot | 3 | extremal index, blocks method |
| `shape` (pot.R) | `tails.shape` | compute + plot | 4 | ξ vs number of exceedances |
| `quant` (pot.R) | `tails.quant` | compute + plot | 4 | quantile vs number of exceedances |
| `gpd.q` (pot.R) | `tails.gpd_q` | compute + plot | 4 | Wald or profile-likelihood CI |
| `gpd.sfall` (pot.R) | `tails.gpd_sfall` | compute + plot | 4 | expected shortfall + profile CI |
| `rlevel.gev` (bmax.R) | `bmax.rlevel_gev` | compute + plot | 4 | return level + profile CI |
| `pot` (potpp.R) | `potpp.pot` → `POTFit` | compute | 5 | point-process POT (ξ, σ, μ, β) |
| `gpdbiv` (bvpot.R) | `bvpot.gpdbiv` → `GPDBivFit` | compute | 6 | logistic dependence, censored likelihood |
| `interpret.gpdbiv` (bvpot.R) | `bvpot.interpret_gpdbiv` | compute | 6 | returns a named Series instead of `cat` |
| `plot.gpd`, `tailplot` (pot.R) | `plot.plot_gpd`, `plot.tailplot` | plot | 7 | returns curve info needed by `gpd_q` |
| `plot.gev` (bmax.R) | `plot.plot_gev` | plot | 7 | residual scatter/QQ |
| `plot.potd` (potpp.R) | `plot.plot_pot` | plot | 7 | 8 diagnostic panels |
| `plot.gpdbiv` (bvpot.R) | `plot.plot_gpdbiv` | plot | 7 | contour plots |
| datasets (data/*.rda) | `datasets.load_dataset` | data | **0 ✔** | done, bit-exact vs R |

Modules mirror the R files: `distributions, utils, eda, bmax, pot, potpp,
bvpot, plot, datasets`.

## 2. Design decisions

1. **Keep computation separate from plotting.** In R, `hill`, `shape`, `quant`,
   `exindex`, `meplot` and the others compute *and* draw. `gpd.q`/`gpd.sfall` go further:
   they need an existing plot, read its `plotmax` and draw on it. In evip every
   function returns its numbers without touching matplotlib, and an optional
   `ax=`/`plot=True` path draws them. `gpd_q` takes an explicit `xmax` (default
   `extend * max(data)`, extend = 1.5, the same as `tailplot`).
2. **No interactive menus.** `plot.gpd/gev/potd/gpdbiv` use `menu()` loops; in
   Python they become `which="tail"|"excess"|"residuals"|"qq"|…` arguments or
   separate functions.
3. **Result objects** are dataclasses (`GPDFit`, `GEVFit`, `POTFit`,
   `BivGPDFit`) with the same fields as the R lists (`par_ests`, `par_ses`,
   `varcov`, `nllh_final`, `convergence`, `threshold`, `p_less_thresh`, …) and a
   readable `summary()`.
4. **Time series.** R's `times` attribute becomes a `pandas.Series` with a
   `DatetimeIndex`; a plain array or Series means "no dates", as in R.
   Calendar blocks (`"month"`, `"quarter"`, `"semester"`, `"year"`) are grouped
   **chronologically** (see §3, bug B4).
5. **Parameterisation.** Keep evir's names and signs (`xi`, `beta`, `sigma`,
   `mu`). Wrap scipy where possible but handle ξ = 0 (Gumbel/exponential limit)
   and support bounds properly; evir's formulas divide by ξ and return garbage
   outside the support.
6. **Optimiser parity.** evir uses R `optim` (Nelder–Mead, `reltol≈1.5e-8`,
   `maxit=500`) with the `1e6` penalty and a Hessian from `optimHess`
   (central differences, absolute step `ndeps=1e-3`). Both are ported literally
   (`_optim.nmmin`, `_rcompat.optimhess`). `legacy=True` runs R's settings and
   reproduces evir bit for bit; the default runs the same algorithm to
   `reltol=1e-13` with restarts. `control=` replaces R's `...`.
7. **R helpers to reimplement exactly**, because results depend on them:
   * `ppoints` (a = 3/8 for n ≤ 10, else 1/2)
   * `var` (ddof=1)
   * `spline(..., n=200)` with method **"fmm"**. The profile CIs are read off this
     interpolant; scipy's `CubicSpline` uses different end conditions.
   * `lowess` (plot smoother only)
   * `acf` (plot only)
   * `lsfit` (simple LS line)
8. **Dependencies.** Required: `numpy`, `scipy`, `pandas`. Optional: `matplotlib`
   (`evip[plot]`). No statsmodels; `lowess` is a ~60-line port.
9. **Naming.** snake_case with R's dots replaced (`gpd.q` → `gpd_q`,
   `rlevel.gev` → `rlevel_gev`). Argument names are kept where valid
   (`nextremes`, `threshold`, `information`, `ci_p`, `like_num`, `k_blocks`).

## 3. Bugs and oddities found in evir (decide: fix or reproduce)

The proposed policy is to **fix by default and record every deviation** in
`docs/differences.md`. Each deviation gets a test against a corrected R version
built inside the reference script, so parity is still checked.

| # | Where | Issue | Proposal |
|---|---|---|---|
| B1 | `gpd.q` (Wald CI), `quant` | Delta-method cross term uses `betavar` where it should use `betahat`: `2*covar*betavar*g*g'` vs the correct `2*covar*betahat*g*g'`. **Every Wald quantile CI from `quant` and `gpd.q(ci.type="wald")` is wrong.** Verified in R on `danish`, u = 10, p = 0.999: evir's se 33.78 vs 25.52 from the direct delta method (gradient' V gradient), about 32% too wide. | **done** (`legacy=True` reproduces R) |
| B2 | `dgev pgev qgev dgpd pgpd qgpd`, all likelihoods | No ξ = 0 case (division by ξ); `dgpd`/`pgpd`/`pgev` don't respect the support | **done:** distributions (limits + support) and likelihoods; `legacy=True` reproduces evir |
| B3 | `gev` vs `gumbel` with numeric `block` | `gev` silently keeps a short last block, `gumbel` warns about it | **done:** warn in both |
| B4 | `gev`, `exindex` with calendar `block` | Groups are keyed by `paste(year, month)` strings, so `tapply` orders them **lexicographically** ("73 10" < "73 2"; year 100 (=2000) < 99). `exindex` then drops the "first and last" block to estimate block length r, which are the wrong blocks. | **done:** chronological order; `legacy=True` = string order |
| B5 | `hill` | Filters to positive data but sizes the index with `length(data)`; `end > #positive` gives NAs | **done:** clamp to positive count |
| B6 | `gpd.q` / `gpd.sfall` profile CI | The search grid runs from the threshold to the *plot's* `plotmax`, so the CI depends on the plot extent, and is read off a 200-point spline grid (resolution-limited) | **done:** exact endpoints by root-finding; legacy grid kept. danish ES(0.999): evir 96.6–394.9 (plot edge) vs 96.6–1001.5 |
| B7 | `rlevel.gev` | Profile over a fixed grid `v*c(0.5,…,4.5)`; the CI can be truncated or coarse | **done:** exact endpoints. Nidd 100-block level: evir upper 815.9 vs 1925.3 (confirmed by brute force) |
| B8 | `gev` likelihood | `sigma < 0` / `min(y) < 0` allow σ = 0 or y = 0 → `log(0)` | **done** |
| B9 | `plot.potd` | `inherits(x, "date")` tests the fit object instead of `times` | moot in pandas |
| B10 | `gpd` PWM | Warning message missing a space; SEs `NA` for ξ > 0.5 | **done** (message fixed, NaN kept) |
| B11 | all ML fits | R's default `optim` tolerance stops short of the optimum: evir's ξ for danish (u = 10) is 0.496806 vs the MLE 0.496985 | **done:** tight tolerance + restarts; `legacy=True` = R's path |
| B12 | `hill(option="quantile")` | Uses the count of *positive* observations as n: wrong tail probabilities for data with non-positive values. BMW losses, p = 0.999, k = 50: evir 0.0982 vs 0.0784 (empirical 0.0782) | **done:** full sample size |
| B13 | `meplot` | `omit` is off by one (`omit=3` drops 2 points; `omit=0` adds an NA point) | **done** |
| B14 | `quant` | Tail probability uses the requested k instead of the actual number of exceedances (ties) | **done** |
| B15 | all observed-information SEs | R's Hessian step is absolute 1e-3: wrong SEs for small parameters (pot on BMW losses: se(ξ) 0.035 vs 0.089) | **done:** relative step |
| B16 | `gpdbiv` | Pairs the two series by position: dates ignored, unequal lengths silently recycled, one NaN makes the likelihood NaN | **done:** pair on common index, error on unequal lengths, drop NaN pairs |
| B17 | `gpdbiv`, `interpret.gpdbiv` | ξ = 0 gives a wrong Fréchet transform (`(1+0)^Inf = 1`); `p12` computed as `1 − F1 − F2 + F12` loses digits | **done:** exponential limit; `p12 = p1 + p2 − V` |
| B18 | `pot`, `decluster` | The span, the gaps and the clusters are taken from consecutive rows, so an unsorted time index silently gives numbers that depend on the row order (shuffled BMW exceedances: σ and μ change, ξ and β do not) | **done:** an unsorted index is sorted by time with a `UserWarning`; missing times are an error |
| B19 | `pot`, `gpd` | Starting values: `pot` starts μ at 0 (`pot(danish + 1000, 1005)`: ξ = −0.56 instead of 0.63, "converged"); the moment start can lie outside the support, and for `pot` it is 0/0 when ξ0 = 0 (R stops) | **done:** μ0 from the observed rate; the exponential fit where the moment start is infeasible |
| B20 | all ML fits | Nelder–Mead's first simplex (0.1 × the largest parameter in every direction) and `optimHess`'s step ignore the parameters' scales, so fits depend on the data's location and units: Siemens 20-day maxima + 1000 give ξ = 0.101 instead of 0.147; in units of 1e-3 the fit stays at its start | **done:** each parameter in its natural unit (1 for ξ, σ or β otherwise) for the simplex, restarts and Hessian step |
| B21 | `interpret.gpdbiv`, `plot.gpdbiv` | The logistic `V` is computed from powers `z^(−1/α)` that underflow for small α: `p12` becomes `p1 + p2` and conditional probabilities exceed 1 (BMW–Siemens fit with α = 0.005: P(X > x \| Y > y) = 2.59) | **done:** V on the log scale; `p12` kept within `[0, min(p1, p2)]` |
| B22 | `gev`, `gpd`, `pot` | Standard errors are reported without comment when ξ < −0.5, where the MLE is not regular (Smith 1985) and they are not valid (Beta(1, 1.5) data: ξ = −2/3) | **done:** a warning (default mode only; not in `shape`/`quant` sweeps) |

## 4. Phases

| Phase | Content | Done when |
|---|---|---|
| **0** ✔ | Scaffold, datasets, R reference dump | `load_dataset` bit-exact vs R (16 tests pass) |
| **1** ✔ | `distributions`, `findthresh`, `decluster`, `_rcompat` (`ppoints`, `seq_length`, `optimhess`, fmm `spline`) | matches R on grids incl. edge cases (41 tests pass) |
| **2** ✔ | `gpd` (ML + PWM, both information types), `riskmeasures`, `gev`, `gumbel`, R's Nelder–Mead port | `legacy=True` bit-exact vs R; default matches R at `reltol=1e-14` to ~1e-6 (51 tests pass) |
| **3** ✔ | EDA: `emplot`, `meplot`, `qplot`, `hill`, `records`, `exindex` | `legacy=True` matches R to ≤1e-12 (62 tests pass) |
| **4** ✔ | `shape`, `quant`, `gpd_q`, `gpd_sfall`, `rlevel_gev`; R's BFGS port; exact profile intervals | `legacy=True` identical to R; fixed endpoints verified by brute force (75 tests pass) |
| **5** ✔ | `pot` (point process) + declustering | `legacy=True` identical to R; works with `gpd_q`/`gpd_sfall`/`riskmeasures` (82 tests pass) |
| **6** ✔ | `gpdbiv`, `interpret_gpdbiv` | `legacy=True` matches R (likelihood bit-exact, fits ≤1e-10); default reaches R's tightly converged optimum (93 tests pass) |
| **7** ✔ | matplotlib layer (`plot.py`, `.plot()` on fits); R's `lowess` and `acf` ports | lowess/acf match R; plots draw exactly the computed numbers; visual check of every plot (105 tests pass) |
| **8** ✔ | guides: 6 executed Jupyter notebooks (`notebooks/`, built by `scripts/build_notebooks.py`) covering the 4 evir demos, McNeil's danish analysis and evir vs evip | every number quoted in the text checked against the outputs |

Phases 1–3 are mostly mechanical. Most of the risk is in phase 4 (profile
likelihoods + spline) and phase 6 (bivariate likelihood).

## 5. Testing strategy

* `tests/reference/generate_reference.R` runs evir in R and writes JSON
  fixtures (hex floats, bit-exact) into `tests/reference/fixtures/`. They are
  committed to the repo, so the tests need no R. Each phase extends the script. It covers:
  * every compute function on the shipped datasets, plus small synthetic cases
    (ties, ξ ≈ 0, short series)
  * each fit twice: with evir defaults, and with tight `optim` control
    (`reltol=1e-14, maxit=1e5`). The tight version gives a sharp target
    (rtol ≈ 1e-6); the default version checks we are in the same place R users
    see (rtol ≈ 1e-3).
* Deterministic functions (EDA, distributions, `findthresh`, `riskmeasures`
  given parameters) are compared at rtol 1e-12.
* Random generators (`rgev`, `rgpd`) can't share R's RNG stream; they are
  tested by distribution (KS test) instead.
* Already in place: `tests/reference/dump_datasets.R` + `tests/test_datasets.py`.

## 6. Decisions

Decided:

1. **Fix vs reproduce:** fix by default; `legacy=True` where numbers differ.
   Every deviation is logged in `docs/differences.md`.
2. **Name:** `evip` (free on PyPI).
3. **Repository:** `liborseda/evip`.
4. **Python floor:** 3.10.
