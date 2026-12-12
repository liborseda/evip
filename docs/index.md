# evip

A Python port of the R package **evir** (*Extreme Values in R*, v1.7-4), Alec
Stephenson's R port of Alexander McNeil's S-PLUS library **EVIS**, later
maintained by Bernhard Pfaff. evip fits the two standard models of extreme
value theory, block maxima (GEV) and peaks over thresholds (GPD and the point
process), with evir's diagnostics, risk measures, confidence intervals and
plots, and ships evir's datasets.

Known evir bugs are fixed by default; functions whose numbers differ from evir
accept `legacy=True`, which reproduces evir exactly ([Differences from
evir](differences.md)).

```bash
pip install evip            # numpy, scipy and pandas
pip install "evip[plot]"    # with matplotlib, for evip.plot
```

```python
import evip
danish = evip.load_dataset("danish")
fit = evip.gpd(danish, threshold=10)    # xi = 0.497 (0.136), beta = 6.98 (1.11)
evip.riskmeasures(fit, [0.99, 0.999])   # value at risk and expected shortfall
evip.gpd_q(fit, 0.999)                  # 99.9 % quantile, profile-likelihood CI
```

![The plots of evip.plot](images/gallery.png)

Source code, issues and the R reference tests:
[github.com/liborseda/evip](https://github.com/liborseda/evip). Licensed
GPL-2.0-or-later, like evir.

```{toctree}
:maxdepth: 2

guides/index
api
differences
```
