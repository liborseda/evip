# API reference

Everything is importable from `evip`; the plots are in `evip.plot`.

## Datasets

```{eval-rst}
.. autofunction:: evip.load_dataset
.. autofunction:: evip.list_datasets
.. autofunction:: evip.dataset_info
```

## Distributions

```{eval-rst}
.. autofunction:: evip.dgev
.. autofunction:: evip.pgev
.. autofunction:: evip.qgev
.. autofunction:: evip.rgev
.. autofunction:: evip.dgpd
.. autofunction:: evip.pgpd
.. autofunction:: evip.qgpd
.. autofunction:: evip.rgpd
```

## Exploratory analysis

```{eval-rst}
.. autofunction:: evip.emplot
.. autofunction:: evip.meplot
.. autofunction:: evip.qplot
.. autoclass:: evip.QPlot
   :members:
.. autofunction:: evip.hill
.. autofunction:: evip.records
.. autofunction:: evip.exindex
.. autofunction:: evip.findthresh
.. autofunction:: evip.decluster
.. autofunction:: evip.block_maxima
```

## Peaks over thresholds

```{eval-rst}
.. autofunction:: evip.gpd
.. autoclass:: evip.GPDFit
   :members:
.. autofunction:: evip.riskmeasures
.. autofunction:: evip.shape
.. autofunction:: evip.quant
.. autofunction:: evip.gpd_q
.. autofunction:: evip.gpd_sfall
.. autoclass:: evip.CIResult
   :members:
.. autofunction:: evip.pot
.. autoclass:: evip.POTFit
   :members:
```

## Block maxima

```{eval-rst}
.. autofunction:: evip.gev
.. autofunction:: evip.gumbel
.. autoclass:: evip.GEVFit
   :members:
.. autofunction:: evip.rlevel_gev
```

## Bivariate peaks over thresholds

```{eval-rst}
.. autofunction:: evip.gpdbiv
.. autoclass:: evip.GPDBivFit
   :members:
.. autofunction:: evip.interpret_gpdbiv
```

## Warnings

```{eval-rst}
.. autoclass:: evip.SmallSampleWarning
```

## Plots

```{eval-rst}
.. automodule:: evip.plot
   :members:
```
