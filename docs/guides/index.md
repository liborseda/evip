# Guides

Notebooks 01–04 follow evir's four demos, with explanations added. Their
sources are MyST notebooks in
[`notebooks/`](https://github.com/liborseda/evip/tree/main/notebooks): open
them in Jupyter with [jupytext](https://jupytext.readthedocs.io), or turn one
into an `.ipynb` with `jupytext --to ipynb notebooks/01_danish_fire_pot.md`.

| guide | topic |
|---|---|
| [0. Introduction](00_introduction.ipynb) | EVT in brief, GEV and GPD, the data sets, a map of the package |
| [1. Danish fire losses](01_danish_fire_pot.ipynb) | peaks over thresholds step by step: tail diagnostics, GPD fit, VaR and expected shortfall with profile-likelihood intervals, threshold sensitivity |
| [2. BMW returns](02_bmw_returns_pot.ipynb) | heavy-tailed returns, clustering (extremal index), declustering, the point-process model |
| [3. S&P 500 and the 1987 crash](03_sp500_block_maxima.ipynb) | block maxima, GEV and Gumbel, return levels |
| [4. BMW and Siemens](04_bmw_siemens_bivariate.ipynb) | joint extremes with the bivariate logistic model |
| [5. evir vs evip](05_evir_vs_evip.ipynb) | the bugs evip fixes, and `legacy=True` |

```{toctree}
:hidden:
:glob:

0*
```
