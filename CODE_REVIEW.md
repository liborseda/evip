# Code review of evip

Reviewed at commit `b6ecbca` (`main`, 2026-12-08): every file in `src/evip`
(3,371 lines), plus a skim of tests, scripts, docs and packaging. The review
changed no source code. The one edit made along the way is the `CLAUDE.md`
correction described in P1-1 (its own commit).

## Verdict

The numerical core is in good shape. The R ports are literal, legacy results
match R to about 1e-12, the defaults are cross-checked by brute force, the
wheel ships the data and the licence, and the README example runs and prints
the numbers it quotes. The code is **not badly bloated**: most of what looks
duplicated (the `_legacy` likelihood twins, the literal `nmmin`/`vmmin`) is
deliberate (see "Looks like bloat, but keep" at the end). The weaknesses are
elsewhere:

1. **Input validation.** Bad or degenerate input gives `ZeroDivisionError`,
   `TypeError: ... 'complex' ...`, "function cannot be evaluated at initial
   parameters", or a "fit" with sigma = 1e-14 that reports success
   (P1-3, P1-4).
2. **Two API traps**: `converged` (0 means success) and the `evip.pot` name
   clash (P1-2, P2-1).
3. **Copy-paste in the interval and optimiser code**, which invites drift
   (P2-2 to P2-4).
4. **Stale text** left over from the phased build (P2-6).
5. **Test hygiene and no CI** (P2-7, P2-8).

## How to read this

- *verified*: I ran it (test suite: 105 passed; R 4.3.3; a wheel build; ruff;
  about 100 edge-case calls).
- *read*: from reading the code only; treat it as a lead, not a fact.
- Effort: **S** under an hour, **M** a few hours, **L** a day or more.
- Line numbers refer to `b6ecbca` and will drift; `pot.py` has since been renamed
  `tails.py` (P2-1).

## Status (updated 2026-12-10)

**Fixed:** P1-1 (`016d345`), P1-2 (`7f51017`), P1-3 (`74e0593`), P1-4
(`3c9b2fe`), P2-1 (`09702ff`), P2-2 (`9cd28f9`); in round 2 (below:
`83d8e15`, `3e50019`, `36bb3e3` and the docs/tests commit after them) P2-3,
P2-6 (except the version number), P3-1 to P3-9, P3-13, P3-15; in round 3
(below) P2-4, P2-7, P3-10, P3-16, and parts of P2-8 to P2-10; on 2026-12-10
P2-8 (CI) and, in round 4 (below), P2-5, P2-9, P2-10 and P3-12. Each fixed
item starts with a note on what was done.
**Open:** none. P3-11 and P3-14 are kept on purpose (notes there). The version
number (P2-6) stayed 0.0.1 for the first release (PyPI, 2026-12-12).

## Round 4: the remaining items (2026-12-10)

- **P2-5, measured first.** Scaled by its own diagonal (unit-free, so data in
  small units cannot trip it), the Hessian of every realistic fit has a
  condition number below 1e3, the worst seen 1e6 (a point-process fit to 8
  exceedances, already under `SmallSampleWarning`); standard errors move by
  less than 1e-3 when the finite-difference step changes 16-fold. A
  conditioning warning would never fire, so none was added. The measurements
  found the real silent problem instead: for ξ < −0.5 the MLE is not regular
  and its standard errors are invalid. `gev`, `gpd` (ML) and `pot` now warn
  there (B22; default mode, not in sweeps).
- **P2-10 and P3-12.** `py.typed`; every public function returns an annotated
  type except the d/p/q distribution functions (scalar in, scalar out, like
  numpy's); mypy (`check_untyped_defs`, Python 3.10, pandas and scipy stubs)
  is clean and runs in CI. Fixed on the way: `summary_table` takes the two
  Series (output byte-identical), thresholds are always `float`,
  `minimize_nll` returns a NaN matrix rather than None without a Hessian.
  `NOTICE` (evir's authors, the R sources behind `_optim`/`_rcompat`), trove
  classifiers, keywords; the sdist holds `src`, `tests` (with fixtures),
  README, NOTICE and `docs/differences.md` (1.1 MB), and its tests pass from
  the unpacked archive; `twine check` passes.
- **P2-9.** Markdown cells quote results as `{{expr:format}}` fields that the
  build evaluates in the kernel (58 fields; a failing field stops the build,
  and CI builds the notebooks on every run). The first build caught one
  drifted number (BMW extremal index 0.65, now 0.66) and a stale bug range.
  Executed outputs stay in git, so GitHub shows them; builds are
  reproducible, so a rebuild only adds what changed. *Round 5:* no longer;
  see P2-9 below.

Checks: golden results identical (85 groups), summaries byte-identical, all
plots in the notebooks unchanged, 193 tests on Python 3.10 (minimum
versions) and 3.15 (latest) in CI.

## Round 3: correctness (2026-12-09)

Asked for: a new pass over every file, every choice questioned, as many bugs
caught as possible. Checked after every step: the golden dump of round 2
(results changed only where intended, listed below), the full suite, and at
the end: the R generator re-run (all 11 fixtures byte-identical), the suite
on Python 3.10 with the declared minimum versions (numpy 1.24.0, scipy 1.10.0,
pandas 2.0.0, matplotlib 3.7.0, pytest 7.0.0: 188 passed, the bit-exact tests
included), and a fuzz of every public function and plot with empty, tiny,
NaN, infinite and mistyped arguments. Commits `2733844` to `36b15c8` and the
wrap-up after them.

Bugs fixed:

- **B19** `pot`: the start values divided by a zero shape estimate.
- **B20**: fits optimised in absolute units, so results depended on the
  location and units of the data. Parameters are now scaled to their natural
  unit, Hessian steps and profile tolerances are relative.
- **B21** `interpret_gpdbiv`, `plot_gpdbiv`: powers underflowed for small α
  (evir: P(X > x | Y > y) = 2.59 at α = 0.005); now on the log scale.
- Default fits crashed (`TypeError`) when `control` held `maxit` or `reltol`.
- `rlevel_gev(legacy=True)` divided by ξ = 0; `gpd_q`/`gpd_sfall` at
  `p <= p_less_thresh` said "fit not at its maximum" instead of the cause.
- Plots: the profile overlay was twice as deep as evir's; `auto_scale=False`
  ignored; `plot_records` lacked evir's band; the threshold axis froze after a
  zoom (P3-10); one-point sweeps warned; an empty `exindex` sweep crashed.
- Bad input: `records([])` raised `IndexError`; `hill` with fewer than 2
  positive values failed inside `findthresh`, and with fewer than `start`
  gave NaN rows (B5); an invalid `alog`/`optlog` was ignored (R: an error);
  `riskmeasures` on a GEV fit raised `AttributeError`; numpy warnings leaked
  from `acf` of a constant series and the distributions at scale 0.
- Profile points where the optimiser hit its limit were used silently (P2-4);
  `profile_ci` now warns. No real-data case triggers it.

R exactness: `legacy=True` now matches R bit for bit, not to about 1e-12: R's
long-double `sum`/`mean`/`var`/`cumsum`, R's `^` (`x * x` for 2), libm
`exp`/`log` where numpy's vectorised versions differ in the last bit, and
evir's literal scalar formulas for the legacy distributions. Standard errors
(LAPACK) and Wald bounds (scipy's `norm.ppf` against R's `qnorm`) agree to
1e-14; see the top of `docs/differences.md`.

Cleanup: one warning path (`_validate.warn` names the caller's line; no
hand-counted `stacklevel`), one choice check (`check_choice`, ten call
sites, messages name the bad value), one parameter table for the four
`summary()` methods, `residuals()` on the GPD and GEV fits (the plots no longer
recompute them), one profile-curve helper in `plot`, an explicit ruff rule set
(the tree is clean), the version read from `evip.__version__`, the scripts
tidied, notebook builds reproducible (fixed cell ids; a rebuild changes only
real outputs).

Tests: warnings fail the suite; legacy comparisons are exact; a missing
fixture is an error; every `pytest.raises` has a `match`; 110 test functions
became 137 (192 collected). Check of the check: summing a legacy likelihood
in double instead of long double passed the old 1e-9 to 1e-12 tolerances and
now fails.

Size: `src/evip` grew from 3,282 to 3,481 lines (the R-exact arithmetic,
validation and the fixes); `plot.py` shrank from 575 to 553.

## Round 2: pruning (2026-12-08)

Asked for: no filler, no bloat. Rule: no result may change. A "golden" dump of
85 result groups (every public function in default and `legacy=True` mode,
plus the data each plot draws, as hex floats) was compared after every step;
everything stayed bit-identical except `riskmeasures`, changed on purpose
(below). `src/evip` went from 3,616 to 3,282 lines (-334, -9 %):

| module | before | after | | module | before | after |
|---|---|---|---|---|---|---|
| `tails` | 548 | 470 | | `_optim` | 358 | 326 |
| `bmax` | 305 | 258 | | `_validate` | 102 | 71 |
| `_rcompat` | 326 | 280 | | `eda` | 254 | 236 |
| `_profile` | 172 | 135 | | `potpp` | 198 | 181 |
| `bvpot` | 395 | 380 | | `plot` | 582 | 575 |

What went:

- **Duplicated machinery.** Two Nelder–Mead restart loops became
  `_optim.nmmin_restarted`; two copies of R's numerical gradient became
  `_rcompat.fmingr`; "invert the Hessian, or fill with NaN" in five fits became
  `minimize_nll(...) -> (result, varcov)` via `inverse_hessian`, which owns the
  warnings; `root_interval` and `bracket_scale` were folded into `profile_ci`
  (one bracketing loop instead of two copies of the `brentq` call).
- **Re-implemented likelihoods.** evir's profile likelihoods for `gpd.q`,
  `gpd.sfall` and `rlevel.gev` are its GPD/GEV likelihoods with one parameter
  substituted; `_pll_q_legacy`, `_pll_s_legacy` and `_rl_pll_legacy` now compute
  that parameter and call `_gpd_nll_legacy` / `_gev_nll_legacy`.
  `_gumbel_nll` is `_gev_nll` at ξ = 0.
- **Repeated preambles.** `gev`/`gumbel` share extraction, checks and result
  building; `tails` has `_params(fit)` and `_one_prob(p)` instead of six
  copies of the same lines.
- **Unused generality.** `spline`'s optional `n`, `xmin`, `xmax` (the default
  `n` also disagreed with R, P3-1), array input to `ppoints`, `root_interval`'s
  `upper_limit` and `max_doublings`, `_lowest`'s `w`, `__all__` in private
  modules, `check_k_blocks` (one caller), `distributions._rng`.
- **Dead code.** The `pd.Series` branch in `plot_rlevel_gev`, an `np.errstate`
  around Python-float arithmetic, NaN filtering that `spline` already does, a
  `delta = 0` in the PWM plotting positions, lambdas assigned to names.
- **Filler text.** Docstrings that restated the code or announced a build
  phase ("the plots follow in phase 7"). Public docstrings now say what a
  caller needs and name the bug ids; `docs/differences.md` has the details.
- **Tests.** `test_phase4.py` became `test_intervals.py` (with the `profile_ci`
  unit tests); the lowess/acf tests joined `test_rcompat.py`; `test_bvpot`
  uses the shared fixture loader.

Intentional change: `riskmeasures` now computes the quantile with the same
`expm1` form as `gpd_q`, so both give the same number (it moved by at most
2.5e-16 relative).

Left alone on purpose: everything under "Looks like bloat, but keep", and
`scripts/build_notebooks.py` (925 lines), which is the guides' content rather
than logic (P2-9).

---

## P1: fix first (misleading API, silent wrong results, false statements)

### P1-1 `CLAUDE.md` promises a laptop auto-pull that was never set up (verified, S)

> **Fixed in `016d345`**: the claim is gone from `CLAUDE.md`. The laptop still
> needs a manual `git pull`, or the timer from Appendix A.

`CLAUDE.md` ("Conventions") said the laptop "pulls by itself via a systemd user
timer (`evip-pull.timer`) every 10 min" and told later sessions to promise the
user that. No such timer was ever created or described to the user: in the whole
session transcript `evip-pull` and `systemd` first appear in the write of
`CLAUDE.md` itself. The user finding the notebooks missing on the laptop fits
that. Remote Control lists the laptop's `evip` folder as `not_available`, so
cloud sessions cannot pull there either.

Fix (done, separate commit): `CLAUDE.md` now says the laptop does not sync by
itself and that each push must be followed by telling the user to run
`git pull`. To really get "keep my laptop in sync", the user installs the timer
once: Appendix A (untested on Omarchy).

### P1-2 `converged` holds R's convergence code, so 0 means success (verified, S)

> **Fixed in `7f51017`.** The four fit classes store `convergence` (R's code,
> `None` for PWM) and expose `converged` as a read-only `bool` through
> `ConvergenceMixin` in `_optim.py`. Covered by `tests/test_api.py`, explained
> in `docs/differences.md`.

`GPDFit.converged` (`pot.py:40`), `GEVFit` (`bmax.py:40`), `POTFit`
(`potpp.py:47`), `GPDBivFit` (`bvpot.py:57`) store `optim(...)$convergence`
unchanged. A successful fit has `converged == 0`, so `if fit.converged:` is true
exactly when the optimiser failed. It is also `None` for PWM fits. evir uses the
same name for the same code, which is why it was kept, but in Python the name
reads as a boolean.

Fix: store `convergence: int | None` (R's code) and add a read-only
`converged` property returning `bool` (`True` for code 0, `None` when no
optimiser ran). Update the four `summary()` strings, `tests/test_fits.py:76`
(compares with R's code) and the notes in `docs/differences.md`.

### P1-3 Time-based functions silently assume a sorted index (verified, S)

> **Fixed in `74e0593`** (logged as B18). The rule chosen: an unsorted index is
> *sorted* (stable) with a `UserWarning`, and missing times raise `ValueError`.
> It is `utils.time_ordered`, used by `pot`, `decluster` and `plot_decluster`;
> tests in `tests/test_validation.py`.

`pot` (`potpp.py`) and `decluster` (`utils.py`) take span and gaps from
consecutive index values (`time_gaps` is a plain `diff`), so a shuffled Series
gives different numbers without a message. Same data, `pot(s, threshold=2.0)`
vs `pot(s.sample(frac=1), threshold=2.0)`: sigma 0.773 vs 0.805 and mu 0.320 vs
0.663 (xi and beta unchanged). `decluster` on a shuffled exceedance series keeps
a different set of cluster maxima. evir's time series are ordered by
construction; pandas Series are not.

Fix: one helper (next to `as_series`) that either raises
`ValueError("index must be sorted in increasing order")` or calls
`sort_index()` with a documented note. Pick one rule, use it in both, add a
shuffled-input test.

### P1-4 Bad input gives cryptic exceptions or degenerate "fits" (verified, M)

> **Fixed in `3c9b2fe`** with `evip/_validate.py`: every row of the table now
> raises a `ValueError` that names the problem, one test per row in
> `tests/test_validation.py`. Choices made: minimum sizes are parameters + 1
> (`gev` 4, `gumbel` 3, `gpd` 3, `pot` 4, the last counted after declustering);
> a `SmallSampleWarning` below 15 maxima or exceedances (not inside the `shape`
> and `quant` sweeps); NaN observations ignored in block maxima. With
> `legacy=True` only inputs that make evir fail are rejected. The limits come
> from a small simulation, described under "Input checks" in
> `docs/differences.md`.

Observed with default settings, on simulated data:

| Call | Result today | Better |
|---|---|---|
| `gev(x, block=n)` (one maximum) | `ZeroDivisionError` | `ValueError`: need at least k blocks |
| `gev(x, block=len(x)+80)` | `ZeroDivisionError` | same |
| `gev(x[:30], block=10)` (3 maxima) | 3 of 5 seeds: sigma ~ 1e-14, xi up to 14, `converged == 0`, NaN SEs; other seeds: SE(xi) ~ 1.7 and no warning | refuse below a documented minimum, or warn |
| `gev` with a NaN maximum, or constant data | `ValueError: function cannot be evaluated at initial parameters` | name the cause |
| `gpd(x, nextremes=2)` | same cryptic message | "need at least N exceedances" |
| `pot(s, threshold=above max)`, or 1 exceedance | `ZeroDivisionError` | `ValueError` |
| `rlevel_gev(fit, k_blocks=0)` | `ZeroDivisionError` | validate `k_blocks > 1` |
| `rlevel_gev(fit, k_blocks=-5)` | `TypeError: '<=' not supported between instances of 'complex' and 'float'` | same |
| `rlevel_gev(fit, k_blocks=1)` | `ValueError: math domain error` | same |
| `rlevel_gev(fit, conf=1.5)` | `OverflowError` | validate `0 < conf < 1` |
| `rlevel_gev(fit, conf=0)` | `ValueError: f(a) and f(b) must have different signs` | same |
| `riskmeasures(fit, 1.5)` or `nan` | a row of NaN, silently | validate `0 < p < 1` |
| `riskmeasures(fit, 1.0)` | `inf` plus a leaked numpy "divide by zero in power" warning | `ValueError` |

Also: NaN handling is accidental. `gpd`, `pot`, `hill`, `emplot`, `meplot`,
`qplot`, `records` drop NaN (inherited from R's `sort()`), `gpdbiv` drops NaN
pairs (documented, B16), while `block_maxima` and `exindex` propagate NaN with a
numpy `RuntimeWarning` and `gev` then fails as above.

Fix: a small `_validate.py` (`check_prob`, `check_conf`, `check_min_obs`,
`clean_series`) used at every public entry point; one sentence in
`docs/differences.md` stating the NaN rule; a parametrised `pytest.raises` test
per row of the table. This is the most valuable item in the list.

---

## P2: should fix (duplication, API shape, tests, packaging)

### P2-1 `evip.pot` is both a module and a function (verified, S)

> **Fixed in `09702ff`.** The module is now `evip/tails.py`; the import-order
> hack is gone and `tests/test_api.py` checks that no submodule shares a name
> with a public name.

`import evip.pot as m` returns the **function** (the `potpp.pot` re-export),
while `sys.modules["evip.pot"]` and `from evip.pot import gpd` use the
**module** `pot.py` (GPD fits, `shape`, `quant`, `gpd_q`, `gpd_sfall`). It works
only because `__init__.py` imports `potpp` last, guarded by a test. Rename the
module (`pot.py` to `tails.py`, say) while the project is at 0.0.1 and module
paths are not yet anyone's API.

### P2-2 Three copies of the profile-likelihood interval tail (read, M)

> **Fixed in `9cd28f9`:** `_profile.bracket_scale` and `_profile.profile_ci`,
> plus `tails._tail_ci` for the two GPD functions. The results are bit for bit
> the same (17 interval calls compared with hex floats before and after). The
> quantile's SE as bracketing scale for the expected shortfall is kept, with a
> comment saying why it is fine.

`gpd_q` (`pot.py:401-475`), `gpd_sfall` (`pot.py:479-525`) and `rlevel_gev`
(`bmax.py:224-285`) end with the same steps: build a `Profile`, compute `lmax`,
pick a bracketing scale (SE from `_quantile_se`, else `0.1 * |est - u|`), call
`root_interval`, call the display-grid loop (`_display_grid` / `bmax.py:283`),
wrap in `CIResult(..., profile=prof.frame())`. Only the `nll_given` closure and
the fallback starts differ. Note the quantile's SE is used as the scale for the
expected shortfall too, which works but is off-label. Fix: one
`_profile_ci(...)` in `_profile.py`; about 35 lines fewer and one place to
change the bracketing heuristic. The `legacy` branches stay separate.

### P2-3 Two different functions called `_rpow` (verified, S)

> **Fixed in `83d8e15`:** the scalar one is `_rcompat.r_pow` (bvpot imports it
> from there); the array one, used only in `distributions`, is `_pow`.

`distributions.py:33` is the array version (adds `+ 0.0` so `-0.0` behaves as in
R); `pot.py:327` is a scalar `math.pow` wrapper (overflow gives `inf`, domain
error gives `nan`). `bvpot.py:31` imports the second from `pot`. Move both to
`_rcompat` with distinct names (`r_pow`, `r_pow_scalar`).

### P2-4 Optimiser plumbing is written twice (read, M)

> **Fixed:** one restart loop (`nmmin_restarted`), one gradient (`fmingr`)
> in `83d8e15`; in round 3 `Profile` counts points that hit `maxit` and
> `profile_ci` warns about them.

- Restart loops: `minimize_nll` (`_optim.py:175`: up to 5 restarts, reltol 1e-13)
  and `Profile.__call__` (`_profile.py:75-119`: 3 restarts, reltol 1e-12,
  `maxit=5000`, a different acceptance rule). One
  `nm_restarts(fn, start, reltol, maxit, restarts)` in `_optim` would do.
- Numerical gradient: `_rcompat._num_grad` (`:79`) and `_optim._fmingr`
  (`:220`) are two copies of R's central difference.
- `Profile` and `root_interval` never look at `res.convergence`: a profile
  point where Nelder-Mead hit `maxit` is accepted silently, and the interval
  endpoints are read from those points. Count non-converged points and warn.

### P2-5 Ill-conditioned Hessians are accepted without comment (verified, S)

> **Closed in round 4, by measurement:** no realistic fit has an
> ill-conditioned (diagonally scaled) Hessian, so no check was added; the
> silent problem the measurements found, ξ < −0.5, now warns (B22). The case
> quoted (3 block maxima) is rejected since P1-4.

`invert_hessian` (`_optim.py:199`) reacts only to an exactly singular matrix.
An ill-conditioned one inverts "successfully" and yields huge SEs (the 3-block
`gev` case in P1-4). Its annotation says `-> np.ndarray` but it returns `None`
for `None`. Warn when `np.linalg.cond(H)` is above about 1e10.

### P2-6 Stale text from the phased build (verified, S)

> **Fixed in round 2:** no stale "phase" text is left in the code, README or
> `docs/differences.md` (the fixture file `phase4.json` keeps its name), the
> README status is current, `PORT_PLAN.md` has a "historical" banner, a corrected B2
> row and ordered bug ids. The version number is left to the next release.

- "phase N" in code: `bvpot.py:16`, `pot.py:4`, `potpp.py:3`, `eda.py:4`,
  `bmax.py:3`, `utils.py:79`. In docs: `docs/differences.md:59,105,209,285` and
  the closing "Planned: Phase 8: guides" (`:296`); the plots and guides exist.
- `README.md` "Status: early work ... Done so far:" lists a subset; everything
  in `PORT_PLAN.md` section 4 is done (no mention of `gpdbiv`, plots, notebooks).
- `PORT_PLAN.md`: the B2 row still says "likelihoods in phase 2"; the bug table
  is out of order (B11 after B17); the whole file is now historical, so add a
  banner pointing to README / CLAUDE.md / `docs/differences.md`.
- `docs/differences.md` says `gpd` "raises `ValueError` with fewer than 2
  exceedances"; exactly 2 fails with the cryptic message of P1-4. The message
  itself reads "only 1 exceedances".
- `pyproject.toml` `version = "0.0.1"` although all phases are complete.

### P2-7 Test hygiene (verified unless marked, S to M)

> **Fixed:** `test_phase4.py` renamed (round 2), the unused `request`
> argument removed, error paths tested (P1-4); in round 3 warnings fail the
> suite, a missing fixture is an error, and the x86-64 requirement of the
> bit-exact tests is documented (README, `CLAUDE.md`).

- Blanket `filterwarnings("ignore::RuntimeWarning", "ignore::UserWarning")` as
  `pytestmark` in `test_bvpot.py:13`, `test_fits.py:23`, `test_phase4.py:15`,
  `test_pot.py:12`, `test_plot.py:18`. This hides the warnings the library
  raises on purpose (failed Hessian, `p <= p_less_thresh`) and lets any new
  unexpected warning pass. Use `-W error` globally, `pytest.warns` where a
  warning is the point, and targeted ignores elsewhere.
- Missing fixtures skip instead of failing (`conftest.py:26`,
  `test_bvpot.py:34`, `test_datasets.py:52`). A deleted JSON turns the suite
  green by skipping. Fail when `tests/reference/fixtures/` exists but the named
  file does not.
- `tests/test_phase4.py` is named after a build phase (it covers `shape`,
  `quant`, `gpd_q`, `gpd_sfall`, `rlevel_gev`): rename to `test_profile_ci.py`.
- No test exercises an error path (P1-4); add them with the validation.
- Legacy `gpdbiv` exactness relies on 80-bit `long double`
  (`bvpot.py:195-200`, `_LONG_DOUBLE`). On platforms where `np.longdouble` is
  64-bit (Windows, macOS arm64) the tests assert exactness unconditionally
  (*read*, unverified there). Mark them `skipif(not _LONG_DOUBLE)` or loosen.
  **Fixed in round 5:** `conftest.assert_r`, exact on x86-64 Linux and to 1e-5
  elsewhere; CI runs macOS and Windows.
- `tests/test_bvpot.py:29` has an unused `request` argument.

### P2-8 No CI; declared minimum versions are untested (verified, S)

> **Fixed:** `.github/workflows/ci.yml` builds the wheel and tests it on
> Python 3.10 with the declared minimums (numpy 1.24.0, scipy 1.10.0, pandas
> 2.0.0, matplotlib 3.7.0, pytest 7.0.0) and on 3.15 with the latest, where it
> also runs ruff and executes the notebooks. Only x86-64 Linux: the legacy
> tests are bit-exact there. (Round 5 added macOS and Windows.)

There is no `.github/`. `pyproject.toml` declares Python 3.10, numpy 1.24,
scipy 1.10, pandas 2.0, matplotlib 3.7, but only Python 3.13 with current
packages ever runs. Add a GitHub Actions matrix (3.10 and 3.13; lowest-direct
and latest), running `pytest -W error`, `ruff check` and a wheel build.

### P2-9 Notebooks: repo growth and number drift (read, S to L)

> **Fixed:** builds are reproducible (fixed cell ids, round 3); CI executes
> the notebooks; quoted numbers are computed fields (round 4). Round 5: the
> guides' sources are MyST notebooks (`notebooks/*.md`, 37 kB in place of
> 1.4 MB of executed `.ipynb` and a 989-line script of string literals); the
> executed notebooks are built for the documentation site
> (`.github/workflows/docs.yml`, GitHub Pages) and are not committed, so git
> history no longer grows with PNGs. The executed text outputs and filled
> fields were identical to the last committed notebooks.

`notebooks/` is 1.5 MB, mostly embedded PNG outputs, regenerated wholesale by
`scripts/build_notebooks.py` (925 lines, the largest Python file in the repo,
with cells as Python string literals). Every rebuild adds up to 1.5 MB of
poorly compressible blobs to git history (`.git` is 3.8 MB today). The numbers quoted in markdown cells are
typed by hand (`CLAUDE.md` says so), so they can drift. Options: a smoke test
that executes the notebooks (nbclient is already in the `docs` extra; **S**),
fill quoted numbers from computed values instead of typing them (**L**), commit
executed outputs only at releases (**S**).

### P2-10 Packaging polish (verified, S)

> **Fixed:** `[tool.ruff]`, `[project.urls]`, the version read from
> `evip.__version__`, ruff in the `dev` extra (round 3); `py.typed`,
> classifiers, sdist rules, `NOTICE` (round 4).

The wheel is fine: 26 files, 916 KiB, CSVs, `manifest.json` and the licence
included. Missing: `py.typed` (the code is annotated), `[project.urls]`,
classifiers, sdist rules (the default sdist pulls in `notebooks/` 1.5 MB and
`tests/reference/fixtures` 1.6 MB; decide whether that is wanted), a `NOTICE`
crediting the evir authors (the package docstring and README already do; this
is a GPL derived work), and a `[tool.ruff]` section. The `dev` extra pulls
`rdata`, which only `scripts/convert_datasets.py` needs.

---

## P3: nits (each S)

> **Fixed in round 2:** 1 (`n` is required), 2, 3, 4, 5, 6 (`riskmeasures`
> uses `_g`; with `p` checked to be in (0, 1) nothing warns), 7, 8, 9
> (`bmax.RL_KEEP_CONF`), 13, 15. **Round 3:** 10 and 16 fixed; 11 kept (R's
> `end:start` runs either way, and evir plots it so); 14 kept (the closures are
> called at once; B023 is ignored in the ruff config with that reason). 12 fixed
> in round 4 (return annotations, mypy in CI).

1. `_rcompat.spline` default `n` (`_rcompat.py:199-204`): verified against
   R 4.3.3, which evaluates `3 * length(x)` *after* collapsing ties (6 x values
   with one duplicate give 15 points); evip gives 18, and the docstring says
   "as in R". Every caller passes `n=200`, so nothing is affected today. Fix the
   default or make `n` required.
2. `_rcompat._lowest(..., w, ...)` (`:221`): `w` is never used. `__all__`
   (`:16`) leaves out `lowess` and `acf`, both used by `plot.py`.
3. `pot.py:17` unused import `chi2_cut` (removed with P2-2); `pot.py:269` unused unpacked `x`;
   `_legacy_profile_grid` imports `vmmin` inside the function (`:368`, no
   circular import exists) and discards `sx, sy` (`:379`).
4. Assigned lambdas: `eda.py:162` (`pad`), `pot.py:238-239` (`gfunc`, `gderiv`).
5. `pot._quantile_se` last line (`:233`) is a long conditional that equals
   `np.sqrt(np.where(var >= 0, var, np.nan))`. `_g_deriv` (`:216`) uses the
   naive `(a**-xi - 1)/xi` while `_g` uses `expm1`; harmless above |xi| ~ 1e-6.
6. `riskmeasures` (`pot.py:180-203`) re-implements the quantile with the naive
   formula instead of the `_g(a, xi)` helper defined just below it (`:207`), and its
   `np.errstate(divide="ignore")` (`:201`) wraps the shortfall line, not the
   `a ** (-xi)` that warns at `p = 1`.
7. `CIResult` (`_profile.py:46-55`): `as_series` builds its dict twice;
   `__iter__` yields (lower, estimate, upper) while the fields are (estimate,
   lower, upper). Deliberate (evir's `c(lower, estimate, upper)`), but say so in
   the class docstring.
8. `POTFit.plot` docstring (`potpp.py:73`) says "See `evip.plot.plot_pot`"
   twice.
9. `plot_rlevel_gev` (`plot.py:438-474`): the `isinstance(d, pd.Series)` branch
   (`:466`) is dead, because `GEVFit.data` is always an `ndarray`
   (`bmax.py:35`). The 0.9999 cut-off is a literal in `plot.py` and in
   `bmax.py` (`keep_conf=0.9999`); name it once.
10. `plot._top_threshold_axis` (*read*): `FixedLocator(ax.get_xticks())` freezes
    the top-axis ticks when the plot is drawn; after zoom or pan in an
    interactive backend the labels no longer match. Use
    `secondary_xaxis("top", functions=(fwd, inv))`.
11. `hill(start > end)` is accepted and returns a reversed range (verified:
    `hill(x[:50], start=100)` returns 51 rows). Validate `start <= end`.
12. `block_maxima` and `findthresh` lack return annotations; run a type checker
    in CI together with `py.typed`.
13. `distributions._rng` (`:39`) is a one-line wrapper around
    `np.random.default_rng`; inline it.
14. Closures over loop variables (ruff B023) at `bmax.py:252`, `pot.py:376`,
    `tests/test_distributions.py:88`, `tests/test_phase4.py:101,132` are called
    immediately, so they are harmless; bind with default arguments to stay safe
    under refactoring.
15. `scripts/make_gallery.py:7` uses `from evip import *`.
16. Lint noise: `ruff check --select F,E,W,B,C4,SIM,UP,ARG,PLW,RUF` gives 161
    findings, 75 of them ambiguous-Unicode (the xi, en dash and multiplication
    signs in docstrings are deliberate). With a small `[tool.ruff]` config
    (ignore RUF001-003, E501) the rest becomes actionable.

---

## Looks like bloat, but keep

- `_gev_nll_legacy`, `_gumbel_nll_legacy`, `_gpd_nll_legacy`, `_pp_nll_legacy`,
  `_bv_nll_legacy` next to their vectorised twins. Legacy needs scalar `math`
  and `fsum` / long-double accumulation to match R bit for bit; merging them
  would break the 1e-12 parity.
- The literal ports `nmmin`, `vmmin`, `optimhess`, fmm `spline`, `lowess`,
  `acf` (about 700 lines): they are why `legacy=True` reproduces R.
- The parallel `legacy` branches of `gpd_q`, `gpd_sfall` and `rlevel_gev`:
  evir's grid-plus-spline interval is genuinely different from exact
  root-finding (B6, B7).
- `src/evip/data/*.csv` next to `tests/reference/datasets/*.csv`: the second set
  is the independent R dump used as ground truth.
- `docs/differences.md`: long, but it is the contract for the fix-by-default
  policy.

## Suggested order of work

1. ~~P1-1 to P1-4, P2-1 to P2-4, P2-6, P2-7, most of P3~~ done.
2. ~~P2-8, CI~~ done.
3. ~~P2-5, P2-9, P2-10, P3-12~~ done (round 4).
4. ~~CI on macOS and Windows~~ done (round 5): the legacy comparisons with R go
   through `tests/conftest.py:assert_r`, exact on x86-64 Linux (80-bit long
   double, glibc's libm) and to 1e-5 elsewhere, the gap measured with double
   sums (7e-6, `gpdbiv` with Nelder–Mead at reltol 1e-14). On macos-26-arm64
   and windows-2025, Python 3.15: 192 passed, 1 skipped (the long-double sum
   test).

## Not covered

No tests on Linux on ARM or with musl. (Round 3 ran the declared minimum
versions, re-executed the notebooks and re-ran the R generator.)

---

## Appendix A: laptop sync, one-time setup (untested on Omarchy)

Run on the laptop. It fast-forwards `~/code/evip` every 10 minutes and fails
loudly (see `journalctl --user -u evip-pull`) if the clone has diverged.

```bash
mkdir -p ~/.config/systemd/user
cat > ~/.config/systemd/user/evip-pull.service <<'UNIT'
[Unit]
Description=Fast-forward ~/code/evip from GitHub

[Service]
Type=oneshot
WorkingDirectory=%h/code/evip
ExecStart=/usr/bin/git pull --ff-only --quiet
UNIT
cat > ~/.config/systemd/user/evip-pull.timer <<'UNIT'
[Unit]
Description=Pull evip every 10 minutes

[Timer]
OnBootSec=2min
OnUnitActiveSec=10min

[Install]
WantedBy=timers.target
UNIT
systemctl --user daemon-reload
systemctl --user enable --now evip-pull.timer
systemctl --user list-timers evip-pull.timer
```
