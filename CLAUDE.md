# evip: working notes for Claude

Python port of R package **evir 1.7-4** (McNeil's EVIS). Repo: `liborseda/evip`
(push from cloud sessions works). Original R source: clone `cran/evir`
(public) when needed; read `R/*.R` there for the function being ported.

## Status
All phases 0–8 done (see `PORT_PLAN.md` §4): the port and the guides.

## Documentation site
- https://liborseda.github.io/evip/ (Sphinx, myst-nb, furo; `docs/conf.py`):
  `docs/index.md`, `docs/guides/index.md`, `docs/api.md` (autodoc, grouped by
  hand: add new public names there), `docs/differences.md`.
- The guides' sources are MyST notebooks, `notebooks/*.md`: edit those.
  `scripts/build_notebooks.py` executes them into `docs/guides/*.ipynb`
  (gitignored; executed notebooks are not committed); quote results in
  markdown as `{{expr:format}}` fields, which the build evaluates in the
  kernel, never as typed numbers. Then `sphinx-build -W docs docs/_build/html`.
- `.github/workflows/docs.yml` builds on pushes, pull requests and dispatch,
  and publishes from `main` to GitHub Pages (Settings, Pages, Source: GitHub
  Actions; turned on 2026-12-12, first deploy that day). Re-run with
  `gh workflow run docs.yml -R liborseda/evip --ref main`. The session's
  network cannot open liborseda.github.io: check a deploy in the job log
  ("Reported success!").

## Upstream fixes for evir
- `upstream/evir/`: fixes for evir 1.7-4's R code, one diff per bug in
  `patches/` (B1–B22, plus `ES`) and all in
  `evir-1.7-4-fixes.diff`; `REPORT.md` for the maintainer (Bernhard Pfaff);
  `check_fixes.R [library]` checks each fix independently (CRAN 1.7-4: 0 of
  22 pass; patched: 25 of 25). Made 2026-12-12 on a `fixes` branch of a
  `cran/evir` clone (one commit per diff); `R CMD check` of the patched
  package is OK. The user sends the report; it has not been sent yet.

## Policy (decided by the user)
- Fix evir bugs **by default**; `legacy=True` reproduces evir exactly.
- Log every deviation in `docs/differences.md`; add bug ids to
  `PORT_PLAN.md` §3 (B1–B22 used so far; next is B23).
- Package name `evip`, Python >= 3.10, GPL-2.0-or-later.

## How the code is organised
- `_rcompat.py`: R helpers, bit-exact down to R's order of rounding (`seq_sum`
  adds in sequence; `r_sum`/`r_mean`/`r_var`/`r_cumsum` in `LDOUBLE` =
  `np.longdouble`, R's long double; `r_pow` = R's `^`: `x * x` for 2, libm `pow` otherwise, with
  R's Inf/NaN where Python raises or C differs; `r_exp`, `r_log` likewise),
  `ppoints`, `seq_length`, `fmingr`, `optimhess`, fmm `spline`, `lowess`, `acf`.
  Tested for exact equality with R.
- `_optim.py`: literal ports of R's Nelder–Mead `nmmin` and BFGS `vmmin`;
  `nmmin_restarted` (the one restart loop); `minimize_nll(fn, start, legacy=,
  control=, scale=)` = evir's `optim(..., hessian=TRUE)` and returns
  `(result, varcov)` (`inverse_hessian`: NaN plus a warning where R stops).
  Legacy: R's `nmmin` once + absolute Hessian step 1e-3. Default: each
  parameter in its natural unit, `scale(par)` (1 for ξ, σ or β for σ, β, μ;
  B20), reltol 1e-13 with restarts, infeasible points at inf, Hessian step
  `1e-4 * scale(optimum)` (B15). `Profile` takes the same `scale`.
- Legacy likelihoods and formulas (the legacy distributions too, via
  `distributions._evir`) are written for scalars in R's arithmetic: `math`
  functions or `r_exp`/`r_log`, `r_pow` for `^`, `r_sum` for `sum`. Python's
  `x ** 2` is libm `pow`, not R's `x * x`, and numpy's vectorised `exp`/`log`/
  `pow` differ from libm in the last bit. Default likelihoods use numpy, `inf`
  for infeasible points, ξ = 0 limits.
- `_profile.py`: `CIResult`, `Profile` (warm-started profile likelihood),
  `grid_interval` (evir's grid + spline, legacy) and `profile_ci` (exact
  endpoints; the shared tail of `gpd_q`, `gpd_sfall`, `rlevel_gev`).
- evir's legacy profile likelihoods substitute the profiled quantity and call
  the legacy likelihood (`_gpd_nll_legacy`, `_gev_nll_legacy`); keep it so.
- `_validate.py`: argument checks used at every public entry point
  (`check_prob`, `check_conf`, `check_choice`, `check_count`, `finite_values`,
  the `MIN_*` sizes, `SmallSampleWarning`). With `legacy=True` only inputs that make evir fail are
  rejected; the rules and their evidence are in `docs/differences.md`
  ("Input checks"). New public functions should use it. Its `warn()` is the
  only way evip warns: it attributes the warning to the caller's line outside
  evip (no hand-counted `stacklevel`).
- Fit results keep R's `optim` code in `convergence` (0 = success);
  `converged` is a bool property (`ConvergenceMixin` in `_optim.py`).
- Modules mirror evir files: `distributions`, `utils` (findthresh, decluster,
  block_maxima, time_ordered), `eda`, `bmax`, `tails` (evir's pot.R: gpd,
  riskmeasures, shape, quant, gpd_q, gpd_sfall), `potpp` (the function `pot`),
  `bvpot`, `datasets`; `plot` (matplotlib, imported lazily; `which=` replaces
  evir's menus).
- No module shares its name with a public function (`evip.pot` is the function
  from `potpp.py`; the GPD tools live in `tails.py`); `tests/test_api.py` guards it.

## Testing
- `tests/reference/generate_reference.R` → bit-exact JSON fixtures (hex
  floats) in `tests/reference/fixtures/`. Needs R + evir:
  `apt-get install -y r-base-core` then `R CMD INSTALL <evir clone>`. Each phase
  appends a section to that script (TZ=UTC, C collation are set at the top).
- Tests: legacy == R bit for bit (standard errors and Wald bounds to 1e-14,
  see the top of `docs/differences.md`); default checked against R with
  tight `control` and/or independent brute-force calculations. Keep
  tolerances near the real gap: a loose one hides a lost R-exact sum.
- Compare values that pass through long double, libm or an optimiser with
  R's via `conftest.assert_r`: exact (or the `rtol` given) on x86-64 Linux,
  where the fixtures were made, and to `PORTABLE_RTOL` = 1e-5 elsewhere
  (long double is double on Windows and macOS arm64). Data that evip only
  selects or orders, and plain IEEE arithmetic, stay `assert_array_equal`.
- Warnings fail the suite (`filterwarnings` in `pyproject.toml`): assert an
  expected one with `pytest.warns`, or filter it by its message on the test.
- Run: `.venv/bin/pytest -q`, `.venv/bin/ruff check src tests scripts` and
  `.venv/bin/mypy` (venv: `python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"`).
  The package ships `py.typed`: annotate public functions' returns (the
  d/p/q distribution functions stay unannotated: scalar in, scalar out).
- CI (`.github/workflows/ci.yml`): the tests against the built wheel on
  Linux with Python 3.10 and the minimum versions declared in `pyproject.toml`
  (keep the two in step), and with 3.15 and the latest on Linux, macOS and
  Windows; ruff and mypy on Linux (the guides run in `docs.yml`). It
  runs on pushes to `main` and on pull requests; pushes from cloud sessions
  started no run on 2026-12-10 but did on 2026-12-12. After pushing, check
  `gh run list -R liborseda/evip -L 3` and only if no run appeared start one:
  `gh workflow run ci.yml -R liborseda/evip --ref main`. Branch and tag pushes
  and deletions from cloud sessions fail ("remote end hung up"): work on
  `main`, and leave tags to the user.

## Releasing
- `.github/workflows/release.yml` builds, `twine check`s, tests the wheel and
  publishes with PyPI trusted publishing: the user registers the publisher
  (owner `liborseda`, repo `evip`, workflow `release.yml`, environment `pypi`
  on PyPI, `testpypi` on TestPyPI) on each site. The version lives
  in `src/evip/__init__.py` (`__version__`); the user chose 0.0.1 for the
  first release. PyPI only accepts a run on the tag `v<version>`; a version
  can never be uploaded twice, so try TestPyPI first.
- **0.0.1 was released on 2026-12-12** (tag `v0.0.1` at b94ed6a). Next
  release: bump `__version__`, push, then the user publishes a GitHub release
  with a new tag `v<version>` on `main`; that starts `release.yml`, whose
  `pypi` job waits for the user's approval in the Actions tab (a required
  reviewer on the environment). Tag pushes from cloud sessions fail ("remote
  end hung up"), and this session's network cannot download from
  test-files.pythonhosted.org, so the TestPyPI route (`gh workflow run
  release.yml -R liborseda/evip -f repository=testpypi`, from `main`) can
  upload but not be test-installed here. After the upload, check
  `curl -s https://pypi.org/pypi/evip/json` and install it in a clean venv.

## Conventions
- **Keep the user's laptop in sync with GitHub** (user's standing request):
  commit and push to `main` after every piece of work. The laptop
  (`omarchy`, Arch/Omarchy, clone at `~/code/evip`) does **not** pull by
  itself: no timer or hook is installed there (an earlier version of this
  file claimed a systemd timer; it was never set up). As of 2026-12-08
  `list_computer_folders` lists its `evip` folder as `not_available`, so cloud
  sessions cannot pull there either. After pushing, tell the user the commit
  is on GitHub and to run `cd ~/code/evip && git pull`. `CODE_REVIEW.md`
  (Appendix A) has a one-time systemd timer they can install. If Remote
  Control ever offers the folder, run `git pull --ff-only` there after pushing.
- Style (user's request): lean code, no filler. Docstrings say what a caller
  needs and cite bug ids; evir's details live in `docs/differences.md`.
  Refactors keep results bit-identical unless a change is intended and logged.
- Commits are authored and committed by the user, Libor Seda (GitHub
  `liborseda`), who directs the work; Claude is credited by the trailers.
  In a fresh clone, before the first commit: `git config user.name "Libor
  Seda"` and `git config user.email "$(git log -1 --format=%ae)"`. The
  history up to 2026-12-12 was rewritten from "Claude" to the user that day
  (same trees, dates and messages; hashes in `CODE_REVIEW.md` updated).
- Commit messages end with the session's Co-Authored-By / Claude-Session lines.
- Keep tool output small (grep test summaries; avoid printing fixtures).
