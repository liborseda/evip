"""Point-process POT against R (fixtures/pot.json)."""

import numpy as np
import pandas as pd
import pytest
from conftest import num, scalar

from evip import load_dataset
from evip.tails import gpd, gpd_q, gpd_sfall, riskmeasures
from evip.potpp import pot

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning", "ignore::UserWarning")


def _data(name):
    s = load_dataset(name.lstrip("-"))
    return -s if name.startswith("-") else s


def _opt(v, cast=float):
    x = scalar(v)
    return None if np.isnan(x) else cast(x)


def _cases(fixture):
    return fixture("pot")["pot"]


def _fit(c, **kw):
    return pot(_data(c["data"]), threshold=_opt(c["threshold_arg"]),
               nextremes=_opt(c["nextremes_arg"], int), run=_opt(c["run"]), **kw)


def _corr(v):
    return v / np.sqrt(np.outer(np.diag(v), np.diag(v)))


def test_pot_legacy_matches_r(fixture):
    for c in _cases(fixture):
        ref, f = c["default"], _fit(c, legacy=True)
        for k in ("threshold", "n_exceed", "span", "p_less_thresh", "intensity"):
            assert getattr(f, k) == pytest.approx(scalar(ref[k]), rel=1e-14), k
        np.testing.assert_array_equal(f.data.to_numpy(), num(ref["values"]))
        idx = f.data.index
        t = ((idx - pd.Timestamp(0)) / pd.Timedelta(days=1)) if isinstance(idx, pd.DatetimeIndex) else idx
        np.testing.assert_array_equal(np.asarray(t, float), num(ref["days"]))
        np.testing.assert_allclose(f.par_ests.to_numpy(), num(ref["par_ests"]), rtol=1e-12)
        assert f.nllh_final == pytest.approx(scalar(ref["nllh_final"]), abs=1e-9)
        np.testing.assert_allclose(f.par_ses.to_numpy(), num(ref["par_ses"]), rtol=1e-5)


def test_pot_default_matches_tight_r(fixture):
    for c in _cases(fixture):
        f, ref = _fit(c), c["tight"]
        np.testing.assert_allclose(f.par_ests.to_numpy(), num(ref["par_ests"]), rtol=2e-5)
        if np.all(np.abs(f.par_ests.to_numpy()[:3]) > 0.3):  # else B15: R's step is wrong
            np.testing.assert_allclose(f.par_ses.to_numpy(), num(ref["par_ses"]), rtol=2e-3)
            vc = num(ref["varcov"]).reshape(3, 3, order="F")
            np.testing.assert_allclose(_corr(f.varcov), _corr(vc), atol=2e-3)
        assert f.nllh_final <= scalar(c["default"]["nllh_final"]) + 1e-9


def test_pot_fit_feeds_tail_functions(fixture):
    for c in _cases(fixture):
        f = _fit(c, legacy=True)
        rm = riskmeasures(f, [0.99, 0.999])
        np.testing.assert_allclose(np.r_[rm["quantile"], rm["sfall"]], num(c["risk"]), rtol=1e-12)
        np.testing.assert_allclose(list(gpd_q(f, 0.999, legacy=True)), num(c["gpdq"]), rtol=1e-12)
        np.testing.assert_allclose(list(gpd_sfall(f, 0.999, legacy=True)), num(c["sfall"]), rtol=1e-12)
    with pytest.raises(TypeError, match="Wald"):
        gpd_q(f, 0.99, ci_type="wald")


def test_pot_agrees_with_gpd_without_declustering():
    # the point-process likelihood factorises: (xi, beta) equal the GPD MLE
    x = load_dataset("danish")
    p, g = pot(x, threshold=10), gpd(x, threshold=10)
    np.testing.assert_allclose(p.par_ests[["xi", "beta"]].to_numpy(), g.par_ests.to_numpy(), rtol=1e-5)
    assert p.intensity == pytest.approx(g.n_exceed / p.span)
    lo, est, hi = gpd_q(p, 0.999)
    assert lo < est < hi


def test_pot_diagnostics():
    f = pot(load_dataset("danish"), threshold=10)
    assert f.gaps().size == f.n_exceed - 1 and f.residuals().size == f.n_exceed
    assert abs(f.residuals().mean() - 1) < 0.2 and abs(f.gaps().mean() - 1) < 0.2
    assert "Point-process POT fit" in str(f)


def test_pot_numeric_index():
    y = pd.Series(np.random.default_rng(2).pareto(3, 2000), index=np.arange(2000) * 0.5)
    f = pot(y, nextremes=100)
    assert f.span == pytest.approx(999.5) and f.n_exceed == 100
