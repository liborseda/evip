"""Input handling: awkward or invalid input gets a documented fix-up or a clear error."""

import warnings

import numpy as np
import pandas as pd
import pytest

import evip
from evip.utils import decluster


def _series(n=1500, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2000-01-01", periods=n, freq="D")
    return pd.Series(rng.exponential(size=n), index=idx)


# ------------------------------------------------------- unsorted times (B18)
def test_pot_sorts_an_unsorted_index():
    s = _series()
    with pytest.warns(UserWarning, match="not sorted"):
        a = evip.pot(s.sample(frac=1, random_state=1), threshold=2.0)
    b = evip.pot(s, threshold=2.0)
    np.testing.assert_array_equal(a.par_ests.to_numpy(), b.par_ests.to_numpy())
    assert a.span == b.span and a.period == b.period


def test_a_sorted_index_does_not_warn():
    s = _series()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        evip.pot(s, threshold=2.0)
        decluster(s[s > 1.5], run=3)


def test_decluster_sorts_an_unsorted_index():
    ex = _series()
    ex = ex[ex > 1.5]
    with pytest.warns(UserWarning, match="not sorted"):
        a = decluster(ex.sample(frac=1, random_state=2), run=3)
    pd.testing.assert_series_equal(a, decluster(ex, run=3))


def test_missing_times_are_an_error():
    s = _series(50)
    s.index = pd.DatetimeIndex([pd.NaT, *s.index[1:]])
    with pytest.raises(ValueError, match="missing"):
        evip.pot(s, threshold=1.0)
    with pytest.raises(ValueError, match="missing"):
        decluster(s, run=1)


# ------------------------------------------------------------- shared test data
_RNG = np.random.default_rng(0)
X20, X30 = _RNG.gumbel(size=20), _RNG.gumbel(size=30)
EXP = _RNG.exponential(size=2000)
SERIES = _series()
FIT = evip.gpd(EXP, threshold=1.0)
GEV_FIT = evip.gev(_RNG.gumbel(size=400), block=10)


def _with_inf(a):
    return np.r_[a, np.inf]


# --------------------------------------------------------- too little (or odd) data
@pytest.mark.parametrize("call, match", [
    (lambda: evip.gev(X20, block=20), "at least 4 needed, got 1"),       # one maximum
    (lambda: evip.gev(X20, block=100), "at least 4 needed, got 1"),      # block > data
    (lambda: evip.gev(X30, block=10), "at least 4 needed, got 3"),       # was a degenerate fit
    (lambda: evip.gumbel(X20, block=20), "at least 3 needed, got 1"),
    (lambda: evip.gev(np.ones(100), block=10), "all block maxima are equal"),
    (lambda: evip.gpd(EXP, nextremes=2), "at least 3 needed, got 2"),
    (lambda: evip.gpd(EXP, threshold=100.0), "at least 3 needed, got 0"),
    (lambda: evip.gpd(np.r_[np.ones(50), 2 * np.ones(10)], threshold=1.5),
     "all exceedances are equal"),
    (lambda: evip.pot(SERIES, threshold=100.0), "at least 4 needed, got 0"),
    (lambda: evip.pot(SERIES, nextremes=3), "at least 4 needed, got 3"),
    (lambda: evip.pot(pd.Series([1., 2, 3, 4, 5], index=pd.DatetimeIndex(["2000-01-01"] * 5)),
                      threshold=1.5), "span no time"),
    (lambda: evip.gev(_with_inf(X30)), "infinite"),
    (lambda: evip.gpd(_with_inf(EXP), threshold=1.0), "infinite"),
    (lambda: evip.pot(pd.Series(_with_inf(EXP[:99]))), "infinite"),
    (lambda: evip.hill([-1.0, 2.0]), "positive observations: at least 2 needed, got 1"),
])
@pytest.mark.filterwarnings("ignore:final group contains only")
def test_unusable_data_gives_a_clear_error(call, match):
    with pytest.raises(ValueError, match=match):
        call()


def test_pot_counts_exceedances_after_declustering():
    v = np.zeros(300)
    for start in (0, 100, 200):                 # three bursts of 10 consecutive exceedances
        v[start:start + 10] = 10 + np.arange(10)
    s = pd.Series(v, index=pd.date_range("2000-01-01", periods=300, freq="D"))
    with pytest.raises(ValueError, match="at least 4 needed, got 3.*after declustering"):
        evip.pot(s, threshold=5.0, run=3)       # 30 exceedances, but only 3 clusters


def test_legacy_only_rejects_what_makes_evir_fail():
    # 3 maxima / 2 exceedances: evir returns (degenerate) numbers, so legacy=True does too
    with pytest.warns(RuntimeWarning, match="may not have succeeded"):
        evip.gev(X30, block=10, legacy=True)
    evip.gpd(EXP, nextremes=2, legacy=True)
    with pytest.raises(ValueError, match="at least 2 needed, got 1"):
        evip.gev(X20, block=20, legacy=True)
    # NaN: R fails; the optimiser's own message is replaced by one that says why
    with pytest.raises(ValueError, match="starting values"):
        evip.gev(np.r_[X30, np.nan], legacy=True)


# ----------------------------------------------------------------- probabilities
BAD_P = [0.0, 1.0, 1.5, -0.1, float("nan")]


@pytest.mark.parametrize("p", [*BAD_P, [0.5, 1.0]])
def test_riskmeasures_rejects_bad_p(p):
    with pytest.raises(ValueError, match="strictly between 0 and 1"):
        evip.riskmeasures(FIT, p)


@pytest.mark.parametrize("p", BAD_P)
def test_other_probability_arguments_are_checked_too(p):
    for call in (lambda: evip.gpd_q(FIT, p), lambda: evip.gpd_sfall(FIT, p),
                 lambda: evip.quant(EXP, p=p),
                 lambda: evip.hill(EXP, option="quantile", p=p)):
        with pytest.raises(ValueError, match="strictly between 0 and 1"):
            call()


@pytest.mark.parametrize("k", [0, -5, 1, float("nan"), float("inf")])
def test_rlevel_gev_rejects_bad_k_blocks(k):
    with pytest.raises(ValueError, match="k_blocks must be a number greater than 1"):
        evip.rlevel_gev(GEV_FIT, k_blocks=k)


@pytest.mark.parametrize("conf", [0.0, 1.0, 1.5, float("nan")])
def test_confidence_levels_are_checked(conf):
    with pytest.raises(ValueError, match="strictly between 0 and 1"):
        evip.rlevel_gev(GEV_FIT, conf=conf)
    with pytest.raises(ValueError, match="strictly between 0 and 1"):
        evip.gpd_q(FIT, 0.99, ci_p=conf)
    with pytest.raises(ValueError, match="strictly between 0 and 1"):
        evip.records(EXP[:50], conf_level=conf)


def test_ci_zero_still_means_no_interval():
    sh = evip.shape(EXP, models=3, start=20, end=50, ci=0)
    assert sh["lower"].isna().all() and sh["upper"].isna().all()
    with pytest.raises(ValueError, match="or 0 for no interval"):
        evip.shape(EXP, models=3, start=20, end=50, ci=1.5)
    with pytest.raises(ValueError, match="strictly between 0 and 1"):
        evip.hill(EXP, ci=1.5)


# ------------------------------------------------------------------ NaN handling
def test_block_maxima_ignore_nan_and_drop_empty_blocks():
    x = np.arange(1.0, 21.0)
    x[3] = np.nan          # block 0 loses one observation
    x[10:20] = np.nan      # blocks 2 and 3 have none
    with pytest.warns(UserWarning, match="2 block"):
        maxima, lengths = evip.block_maxima(x, 5)
    assert maxima.tolist() == [5.0, 10.0] and lengths.tolist() == [5, 5]
    legacy, _ = evip.block_maxima(x, 5, legacy=True)    # R's max: NaN propagates
    assert np.isnan(legacy).tolist() == [True, False, True, True]


def test_gev_ignores_nan_observations_and_nan_maxima():
    rng = np.random.default_rng(5)
    x = rng.gumbel(size=400)
    xn = x.copy()
    xn[[5, 123, 377]] = np.nan
    maxima = np.nanmax(xn.reshape(-1, 10), axis=1)
    ref = evip.gev(maxima)
    np.testing.assert_array_equal(evip.gev(xn, block=10).par_ests, ref.par_ests)
    np.testing.assert_array_equal(evip.gev(np.r_[maxima, np.nan]).par_ests, ref.par_ests)
    np.testing.assert_array_equal(evip.gev(xn, block=10).data, maxima)


def test_exindex_with_nan_has_no_numpy_warning():
    s = SERIES.copy()
    s.iloc[[10, 500]] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = evip.exindex(s, block=20)
    assert len(out) > 0


# ---------------------------------------------------------------- small samples
def test_small_samples_warn():
    rng = np.random.default_rng(1)
    with pytest.warns(evip.SmallSampleWarning, match="only 8 block maxima"):
        evip.gev(rng.gumbel(size=8))
    with pytest.warns(evip.SmallSampleWarning, match="only 10 exceedances"):
        evip.gpd(evip.load_dataset("danish"), nextremes=10)
    with pytest.warns(evip.SmallSampleWarning, match="exceedances"):
        evip.pot(SERIES, nextremes=10)


def test_enough_data_does_not_warn_and_sweeps_do_not_either():
    rng = np.random.default_rng(2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # degenerate small fits warn otherwise
        warnings.simplefilter("error", evip.SmallSampleWarning)
        evip.gev(rng.gumbel(size=20))
        evip.gpd(EXP, nextremes=15)
        evip.shape(EXP, models=3, start=5, end=50)     # sweeps go down to small k on purpose
        evip.gev(X30, block=10, legacy=True)           # legacy never warns about size


def test_b22_irregular_shape_warns():
    # Beta(1, 1.5) has a bounded tail with xi = -2/3, where the MLE is not regular
    x = np.random.default_rng(1).beta(1, 1.5, size=2000)
    for fit in (lambda leg: evip.gpd(x, nextremes=200, legacy=leg),
                lambda leg: evip.gev(x, block=50, legacy=leg),
                lambda leg: evip.pot(x, nextremes=200, legacy=leg)):
        with pytest.warns(UserWarning, match=r"xi = -0.6\d+ < -0.5: .* not regular"):
            fit(False)
        fit(True)                                      # evir does not warn
    evip.gpd(x, nextremes=200, method="pwm")           # PWM's own theory holds to xi < 0.5
    evip.shape(x, models=3, start=50, end=400)         # sweeps do not warn


def test_warnings_point_at_the_calling_line():
    # raised two to four calls deep inside evip, attributed to this file
    with pytest.warns((UserWarning, RuntimeWarning)) as rec:
        evip.gev(evip.load_dataset("nidd.thresh"), block=50)          # short final block
        evip.shape(EXP, models=3, start=5, end=50)                     # NaN standard errors
    assert {UserWarning, RuntimeWarning} <= {w.category for w in rec}
    assert {w.filename for w in rec} == {__file__}
