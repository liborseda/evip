# Maintaining evip

What is needed to carry on with the project from this repository alone. No
workflow, script or test uses Claude; `CLAUDE.md` is notes in plain Markdown,
worth reading by people too ("How the code is organised", "Testing").

## Where things are

| what | where |
|---|---|
| code, tests, R fixtures, guides, docs | this repository |
| decisions and evir's bugs (B1–B22) | `PORT_PLAN.md`, `docs/differences.md` |
| code reviews: findings, fixes, what is open | `CODE_REVIEW.md` |
| fixes for evir's R code, report to its maintainer | `upstream/evir/` |
| released wheel and sdist | [PyPI](https://pypi.org/project/evip/) |
| website | GitHub Pages, built from `main` by `docs.yml` |

A copy that restores everything above except the website and PyPI:

```bash
git clone --mirror https://github.com/liborseda/evip && git -C evip.git bundle create ../evip.bundle --all
```

`git clone evip.bundle` turns it back into a repository.

## Settings that are not in git

To set again if the repository moves or is created anew:

- GitHub, Settings, Pages: Source "GitHub Actions".
- GitHub, Settings, Environments: `pypi`, with the owner as required reviewer,
  and `testpypi`. `github-pages` appears by itself.
- PyPI, project evip, Publishing: trusted publisher with owner `liborseda`,
  repository `evip`, workflow `release.yml`, environment `pypi` (on TestPyPI:
  `testpypi`). No token is stored anywhere.

## Changing the code

Setup, tests, linters: README, "Development". Beyond those:

- A refactor must not change any result. Compare snapshots from before and
  after; every difference has to be intended and logged in `docs/differences.md`:

  ```bash
  python scripts/golden.py before.json   # then change the code
  python scripts/golden.py after.json
  python scripts/golden.py before.json after.json
  ```

- New R fixtures, on x86-64 Linux with R and evir 1.7-4 (`R CMD INSTALL` of
  `https://github.com/cran/evir`): add the case to
  `tests/reference/generate_reference.R` and run it (usage at its top).
- The website: `python scripts/build_notebooks.py`, then
  `sphinx-build -W docs docs/_build/html` (needs `pip install -e ".[docs]"`).

## Releasing

1. Set `__version__` in `src/evip/__init__.py`, push, wait for green CI.
2. On GitHub publish a release with the new tag `v<version>` on `main`. That
   starts `release.yml`, which builds and tests the wheel.
3. Approve its `pypi` job in the Actions tab. PyPI never accepts the same
   version twice; for a rehearsal run the workflow by hand with `testpypi`.
4. Check what users get, in a clean environment and a checkout of the tag:

   ```bash
   python -m venv /tmp/v && /tmp/v/bin/pip install "evip[plot]" pytest && /tmp/v/bin/pytest -q
   ```

## The evir fixes

The patches rebuild the fixed package from evir 1.7-4:

```bash
git clone https://github.com/cran/evir && cd evir && git checkout 74d68b6
for p in ../evip/upstream/evir/patches/*.diff; do git apply "$p"; done
mkdir ../rlib && R CMD INSTALL -l ../rlib . && Rscript ../evip/upstream/evir/check_fixes.R ../rlib
```
