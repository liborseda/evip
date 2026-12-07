# evip: working notes for Claude

Python port of R package **evir 1.7-4** (McNeil's EVIS). Repo: `liborseda/evip`
(push from cloud sessions works). Original R source: clone `cran/evir`
(public) when needed; read `R/*.R` there for the function being ported.

## Status
Phases 0–7 done (see `PORT_PLAN.md` §4). **Next: phase 8** = explanatory
guides/notebooks (evir's 4 demos, McNeil's danish analysis), written for the
user; the port itself is complete.

## Policy (decided by the user)
- Fix evir bugs **by default**; `legacy=True` reproduces evir exactly.
- Log every deviation in `docs/differences.md`; add bug ids to
  `PORT_PLAN.md` §3 (B1–B17 used so far; next is B18).
- Package name `evip`, Python >= 3.10, GPL-2.0-or-later.

## How the code is organised
- `_rcompat.py`: exact R helpers (`ppoints`, `seq_length`, `r_mean`, `r_var`,
  `optimhess`, fmm `spline`, `lowess`, `acf`).
- `_optim.py`: literal ports of R's Nelder–Mead `nmmin` and BFGS `vmmin`;
  `minimize_nll(fn, start, legacy=, control=)` = evir's `optim(..., hessian=TRUE)`.
  Legacy: R defaults + absolute Hessian step 1e-3; default: reltol 1e-13 with
  restarts + relative Hessian step (B15).
- Legacy likelihoods are written with scalar `math` functions and `math.fsum`
  (approximates R's long-double sums; `bvpot` needs the exact sequential
  long-double sum: `np.cumsum(..., dtype=np.longdouble)`); default likelihoods use numpy, `inf` for
  infeasible points, ξ = 0 limits.
- `_profile.py`: `CIResult`, `Profile` (warm-started profile likelihood),
  `grid_interval` (evir's grid + spline), `root_interval` (exact endpoints).
- Modules mirror evir files: `distributions`, `utils` (findthresh, decluster,
  block_maxima), `eda`, `bmax`, `pot`, `potpp`, `bvpot`, `datasets`; `plot`
  (matplotlib, imported lazily; `which=` replaces evir's menus).
- `evip.pot` must stay the *function*: `__init__` imports `potpp` last.

## Testing
- `tests/reference/generate_reference.R` → bit-exact JSON fixtures (hex
  floats) in `tests/reference/fixtures/`. Needs R + evir:
  `apt-get install -y r-base-core` then `R CMD INSTALL <evir clone>`. Each phase
  appends a section to that script (TZ=UTC, C collation are set at the top).
- Tests: legacy == R (≈1e-12); default checked against R with tight
  `control` and/or independent brute-force calculations.
- Run: `.venv/bin/pytest -q` (venv: `python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"`).

## Conventions
- Commit messages end with the session's Co-Authored-By / Claude-Session lines.
- Keep tool output small (grep test summaries; avoid printing fixtures).
