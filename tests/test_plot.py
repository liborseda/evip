"""Plotting layer: every plot draws, and draws the numbers the computing
functions return."""

import math

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from evip import (  # noqa: E402
    findthresh,
    gev,
    gpd,
    gpd_q,
    gpdbiv,
    gumbel,
    hill,
    interpret_gpdbiv,
    load_dataset,
    pgpd,
    pot,
    records,
    rlevel_gev,
    shape,
)
from evip import plot as P  # noqa: E402
from evip._rcompat import lowess, ppoints, spline  # noqa: E402

DANISH = load_dataset("danish")
BMW = -load_dataset("bmw")


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def fits():
    return dict(gpd=gpd(DANISH, 10), pot=pot(BMW, 0.025, run=5),
                gev=gev(BMW, "semester"), nidd=gev(load_dataset("nidd.annual")),
                biv=gpdbiv(BMW, -load_dataset("siemens"), ne1=100, ne2=100))


def _line(ax, i=0):
    return ax.get_lines()[i].get_xydata()


def test_all_plots_draw(fits):
    f = fits
    calls = [
        lambda: P.plot_emplot(DANISH, alog="xy"), lambda: P.plot_meplot(DANISH),
        lambda: P.plot_qplot(DANISH, threshold=10), lambda: P.plot_hill(DANISH, end=300),
        lambda: P.plot_records(DANISH), lambda: P.plot_exindex(BMW, "quarter"),
        lambda: P.plot_shape(DANISH, models=8, end=300),
        lambda: P.plot_quant(DANISH, 0.999, models=8, end=300),
        lambda: P.plot_decluster(BMW[BMW > 0.03], 5),
        lambda: P.plot_rlevel_gev(f["nidd"], 100, which="data")[0],
        lambda: P.plot_gpd_sfall(f["gpd"], 0.99)[0],
    ]
    calls += [lambda w=w: f["gpd"].plot(w) for w in ("excess", "tail", "residuals", "qq")]
    calls += [lambda w=w: f["gev"].plot(w) for w in ("residuals", "qq")]
    calls += [lambda w=w: f["pot"].plot(w) for w in P._POT_WHICH]
    calls += [lambda w=w: f["biv"].plot(w) for w in ("data", "joint", "survival", "tail1",
                                                    "tail2")]
    for c in calls:
        out = c()
        assert isinstance(out, (matplotlib.axes.Axes, matplotlib.figure.Figure))
        plt.close("all")


def test_bad_arguments(fits):
    with pytest.raises(ValueError, match="which must be 'excess', .* got 'nonsense'"):
        fits["gpd"].plot("nonsense")
    with pytest.raises(ValueError, match="optlog must be"):
        P.tailplot(fits["gpd"], optlog="q")
    with pytest.raises(ValueError, match="alog must be"):
        P.plot_emplot(fits["gpd"].data, alog="z")  # R: invalid "log=z" specification
    with pytest.raises(ValueError, match="extend"):
        P.tailplot(fits["gpd"], extend=1.0)
    with pytest.raises(ValueError, match="Double log"):
        P.plot_gpd(fits["gpd"], "excess", optlog="xy")
    with pytest.raises(ValueError, match="got 'acf'"):
        fits["pot"].plot("acf")


def test_tailplot_draws_evir_curve(fits):
    fit = fits["gpd"]
    ax = P.tailplot(fit)
    pts, curve = _line(ax, 0), _line(ax, 1)
    data = np.sort(fit.data)
    np.testing.assert_array_equal(pts[:, 0], data)
    np.testing.assert_array_equal(pts[:, 1], (1 - fit.p_less_thresh) * (1 - ppoints(data.size)))
    xi, beta = fit.par_ests
    np.testing.assert_array_equal(curve[:, 1], (1 - fit.p_less_thresh)
                                  * (1 - pgpd(curve[:, 0], xi, fit.threshold, beta)))
    c = ax.evip_curve
    assert c["plotmax"] == 1.5 * data.max() and c["alog"] == "xy"
    # evir's location/scale: the tail is a GPD with these parameters
    x = 50.0
    tail = (1 + c["shape"] * (x - c["location"]) / c["scale"]) ** (-1 / c["shape"])
    assert tail == pytest.approx((1 - fit.p_less_thresh) * (1 - pgpd(x, xi, fit.threshold, beta)),
                                 rel=1e-12)


def test_gpd_q_overlay(fits):
    fit = fits["gpd"]
    ax, res = P.plot_gpd_q(fit, 0.999)
    ref = gpd_q(fit, 0.999)
    assert (res.lower, res.estimate, res.upper) == (ref.lower, ref.estimate, ref.upper)
    vx = sorted(line.get_xdata()[0] for line in ax.get_lines()[2:5])
    assert vx == [res.lower, res.estimate, res.upper]
    prof, lmax = res.profile, res.max_loglik
    inside = prof[prof["loglik"] >= lmax - 3.841458820694124 / 2]["x"]
    assert inside.min() >= res.lower - 1e-6 and inside.max() <= res.upper + 1e-6
    assert len(prof) > 40  # evir's display grid is included
    # evir's right-hand axis spans chi2_1(0.999)/2 below the maximum and shows
    # the spline through the profile points within it
    ax2 = ax.figure.axes[1]
    crit = lmax - 10.827566170662733 / 2
    assert ax2.get_ylim() == pytest.approx((crit, lmax), rel=1e-12)
    kept = prof[prof["loglik"] > crit]
    np.testing.assert_array_equal(_line(ax2), np.column_stack(spline(kept["x"], kept["loglik"],
                                                                     200)))


def test_rlevel_profile_plot_shows_evirs_points(fits):
    ax, res = P.plot_rlevel_gev(fits["nidd"], 100, legacy=True)
    kept = res.profile[res.profile["loglik"] > res.max_loglik - 15.136705226623606 / 2]
    assert 3 <= len(kept) < len(res.profile)
    np.testing.assert_array_equal(_line(ax, 0), kept.to_numpy())


def test_profile_grid_does_not_change_interval(fits):
    fit = fits["gpd"]
    a, b = gpd_q(fit, 0.99, like_num=0), gpd_q(fit, 0.99, like_num=50)
    assert (a.lower, a.upper) == (b.lower, b.upper)
    r = rlevel_gev(fits["nidd"], 100)
    assert len(r.profile) >= 21


def test_sweeps_draw_their_numbers():
    h = hill(DANISH, option="xi", end=300)
    ax = P.plot_hill(DANISH, option="xi", end=300)
    np.testing.assert_array_equal(_line(ax, 0)[:, 0], h["k"])
    np.testing.assert_array_equal(_line(ax, 0)[:, 1], h["estimate"])
    np.testing.assert_array_equal(_line(ax, 1)[:, 1], h["lower"])

    def r_range(*cols):  # R's default axis range: the data range plus 4% each side
        v = np.concatenate(cols)
        return v.min() - 0.04 * np.ptp(v), v.max() + 0.04 * np.ptp(v)

    assert ax.get_ylim() == pytest.approx(r_range(h["lower"], h["upper"]), rel=1e-12)
    ax = P.plot_hill(DANISH, option="xi", end=300, auto_scale=False)
    assert ax.get_ylim() == pytest.approx(r_range(h["estimate"]), rel=1e-12)
    s = shape(DANISH, models=6, end=300)
    ax = P.plot_shape(DANISH, models=6, end=300)  # reverse=True by default, as evir
    np.testing.assert_array_equal(_line(ax, 0)[:, 0], -s["exceedances"])
    np.testing.assert_array_equal(_line(ax, 0)[:, 1], s["shape"])
    r = records(DANISH)
    ax = P.plot_records(DANISH)
    for i, col in enumerate(("number", "expected", "upper", "lower")):
        np.testing.assert_array_equal(_line(ax, i), r[["trial", col]].to_numpy(float))


def test_threshold_axis_follows_a_zoom():
    ax = P.plot_hill(DANISH, option="xi", end=500)
    top = ax.child_axes[0]
    ax.set_xlim(100, 200)
    ax.figure.canvas.draw()
    ticks = top.get_xticks()
    assert np.count_nonzero((ticks >= 100) & (ticks <= 200)) >= 3
    label = top.xaxis.get_major_formatter()(150, 0)  # the threshold at k = 150
    assert label == f"{findthresh(DANISH, 150):.3g}"


def test_degenerate_sweeps():
    P.plot_shape(DANISH, models=1)  # one point: no matplotlib warning about the x range
    P.plot_hill([1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="no extremal index estimates"):
        P.plot_exindex(DANISH, 50, start=100, end=10)


def test_residual_plots(fits):
    fit = fits["pot"]
    ax = fit.plot("gaps")
    np.testing.assert_array_equal(_line(ax, 0)[:, 1], fit.gaps())
    np.testing.assert_array_equal(_line(ax, 1)[:, 1], lowess(fit.gaps())[1])
    xi, beta = fits["gpd"].par_ests
    res = fits["gpd"].residuals()
    np.testing.assert_allclose(res, np.log1p(xi * (DANISH[DANISH > 10] - 10) / beta) / xi,
                               rtol=1e-15)
    np.testing.assert_array_equal(_line(fits["gpd"].plot("residuals"), 0)[:, 1], res)
    g = fits["gev"]
    xi, sigma, mu = g.par_ests
    np.testing.assert_allclose(g.residuals(), (1 + xi * (g.data - mu) / sigma) ** (-1 / xi),
                               rtol=1e-13)
    np.testing.assert_array_equal(_line(g.plot("residuals"), 0)[:, 1], g.residuals())
    g = gumbel(BMW, "semester")
    sigma, mu = g.par_ests
    np.testing.assert_allclose(g.residuals(), np.exp(-(g.data - mu) / sigma), rtol=1e-15)


def test_bivariate_grid_matches_interpret(fits):
    f = fits["biv"]
    xx, yy, joint, surv = P._biv_grid(f, 1.1, legacy=False)
    for i, j in [(5, 7), (50, 3), (120, 160), (0, 0)]:
        p = interpret_gpdbiv(f, xx[i], yy[j])
        assert surv[i, j] == pytest.approx(p["p12"], rel=1e-12, abs=1e-15)
        assert joint[i, j] == pytest.approx(1 - p["p1"] - p["p2"] + p["p12"], rel=1e-12)
    _, _, joint_l, surv_l = P._biv_grid(f, 1.1, legacy=True)
    np.testing.assert_allclose(surv_l, surv, rtol=1e-10)
    np.testing.assert_allclose(joint_l, joint, rtol=1e-14)


def test_acf_plot_band():
    x = np.random.default_rng(0).standard_normal(400)
    ax = P.plot_acf(x, 10)
    bands = sorted(line.get_ydata()[0] for line in ax.get_lines()
                   if line.get_linestyle() == "--")
    assert bands == pytest.approx([-1.959963984540054 / 20, 1.959963984540054 / 20])
    assert math.isclose(ax.collections[0].get_segments()[0][1][1], 1.0)
