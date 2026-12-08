"""evip: a Python port of the R package evir (Extreme Values in R).

evir is itself an R port, by Alec Stephenson, of Alexander McNeil's S-PLUS
library EVIS, and has been maintained by Bernhard Pfaff.

evip fixes known evir bugs by default; functions whose results differ from
evir accept ``legacy=True`` to reproduce evir. See ``docs/differences.md``.
"""

from ._profile import CIResult
from ._validate import SmallSampleWarning
from .bmax import GEVFit, gev, gumbel, rlevel_gev
from .bvpot import GPDBivFit, gpdbiv, interpret_gpdbiv
from .datasets import dataset_info, list_datasets, load_dataset
from .distributions import dgev, dgpd, pgev, pgpd, qgev, qgpd, rgev, rgpd
from .eda import QPlot, emplot, exindex, hill, meplot, qplot, records
from .potpp import POTFit, pot
from .tails import GPDFit, gpd, gpd_q, gpd_sfall, quant, riskmeasures, shape
from .utils import block_maxima, decluster, findthresh

__version__ = "0.0.1"
__all__ = [
    "load_dataset", "list_datasets", "dataset_info",
    "dgev", "pgev", "qgev", "rgev", "dgpd", "pgpd", "qgpd", "rgpd",
    "findthresh", "decluster", "block_maxima",
    "gpd", "GPDFit", "riskmeasures", "gev", "gumbel", "GEVFit",
    "emplot", "meplot", "qplot", "QPlot", "hill", "records", "exindex",
    "shape", "quant", "gpd_q", "gpd_sfall", "rlevel_gev", "CIResult", "pot", "POTFit",
    "gpdbiv", "interpret_gpdbiv", "GPDBivFit", "SmallSampleWarning",
]
