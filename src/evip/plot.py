"""matplotlib plots for evip (evir's graphics).

evir draws as a side effect of computing, and its fit plots (``plot.gpd``,
``plot.gev``, ``plot.potd``, ``plot.gpdbiv``) ask for a choice in an
interactive menu. Here every plot is a separate function that takes an
optional ``ax`` (a new figure is made when it is None) and returns the Axes
(or the Figure, for multi-panel plots); the menu choice is the ``which``
argument. The numbers come from the computing functions, so a plot shows
exactly what they return (including evip's bug fixes unless ``legacy=True``).

Requires matplotlib (``pip install evip[plot]``).
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import stats

from ._rcompat import acf as _acf
from ._rcompat import lowess, ppoints, spline
from .distributions import pgpd, qgpd

__all__ = [
    "plot_emplot", "plot_meplot", "plot_qplot", "plot_hill", "plot_records", "plot_exindex",
    "plot_shape", "plot_quant", "plot_decluster", "tailplot", "plot_gpd", "plot_gpd_q",
    "plot_gpd_sfall", "plot_gev", "plot_rlevel_gev", "plot_pot", "plot_gpdbiv", "plot_acf",
]

_PTS = dict(marker="o", mfc="none", mec="k", ms=4, ls="none")
_CI = dict(ls="--", color="tab:red", lw=1)


def _plt():
    try:
        import matplotlib.pyplot as plt
    except ImportError as e:  # pragma: no cover
        raise ImportError("plotting needs matplotlib: pip install 'evip[plot]'") from e
    return plt


def _get_ax(ax):
    if ax is None:
        _, ax = _plt().subplots()
    return ax


def _log_label(label, on):
    return f"{label} (on log scale)" if on else label


def _top_threshold_axis(ax, index, thresholds):
    """evir's top axis: the threshold belonging to each plotted index."""
    from matplotlib.ticker import FixedLocator, FuncFormatter

    order = np.argsort(index)
    xi, th = np.asarray(index, float)[order], np.asarray(thresholds, float)[order]
    top = ax.secondary_xaxis("top")
    top.xaxis.set_major_locator(FixedLocator(ax.get_xticks()))
    top.xaxis.set_major_formatter(FuncFormatter(
        lambda v, _: f"{np.interp(v, xi, th):.3g}" if xi[0] <= v <= xi[-1] else ""))
    top.set_xlabel("Threshold")
    return top


def _sweep_plot(ax, k, est, lower, upper, thresholds, *, reverse, auto_scale, labels,
                xlabel, ylabel):
    ax = _get_ax(ax)
    index = -np.asarray(k) if reverse else np.asarray(k)
    ax.plot(index, est, color="k", lw=1)
    has_ci = lower is not None and np.any(np.isfinite(lower))
    if has_ci:
        ax.plot(index, lower, **_CI)
        ax.plot(index, upper, **_CI)
    if auto_scale:
        vals = np.concatenate([est, lower, upper]) if has_ci else np.asarray(est, float)
        vals = vals[np.isfinite(vals)]
        if vals.size:
            pad = 0.04 * (vals.max() - vals.min() or 1.0)
            ax.set_ylim(vals.min() - pad, vals.max() + pad)
    ax.set_xlim(index.min(), index.max())
    if reverse:
        from matplotlib.ticker import FuncFormatter
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{-v:g}"))
    _top_threshold_axis(ax, index, thresholds)
    if labels:
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
    return ax


# ------------------------------------------------------------------------ EDA
def plot_emplot(data, alog: str = "x", labels: bool = True, ax=None):
    """Empirical survival function ``1 − F(x)`` (evir ``emplot``); ``alog``
    is ``"x"``, ``"y"``, ``"xy"`` or ``""``."""
    from .eda import emplot
    d = emplot(data)
    if "x" in alog:
        d = d[d["x"] > 0]
    ax = _get_ax(ax)
    ax.plot(d["x"], d["y"], **_PTS)
    if "x" in alog:
        ax.set_xscale("log")
    if "y" in alog:
        ax.set_yscale("log")
    if labels:
        ax.set_xlabel(_log_label("x", "x" in alog))
        ax.set_ylabel(_log_label("1 - F(x)", "y" in alog))
    return ax


def plot_meplot(data, omit: int = 3, labels: bool = True, *, legacy: bool = False, ax=None):
    """Sample mean excess function (evir ``meplot``)."""
    from .eda import meplot
    d = meplot(data, omit=omit, legacy=legacy)
    ax = _get_ax(ax)
    ax.plot(d["threshold"], d["mean_excess"], **_PTS)
    if labels:
        ax.set_xlabel("Threshold")
        ax.set_ylabel("Mean Excess")
    return ax


def plot_qplot(data, xi: float = 0.0, trim: float | None = None,
               threshold: float | None = None, line: bool = True, labels: bool = True, *,
               legacy: bool = False, ax=None):
    """Exponential (``xi = 0``) or GPD QQ-plot with evir's least-squares line."""
    from .eda import qplot
    q = qplot(data, xi=xi, trim=trim, threshold=threshold, legacy=legacy)
    ax = _get_ax(ax)
    ax.plot(q.x, q.y, **_PTS)
    if line:
        ax.axline((0.0, q.intercept), slope=q.slope, color="k", lw=1)
    if labels:
        ax.set_xlabel("Ordered Data")
        ax.set_ylabel("Exponential Quantiles" if xi == 0 else f"GPD Quantiles; xi = {xi:g}")
    return ax


def plot_hill(data, option: str = "alpha", start: int = 15, end: int | None = None,
              reverse: bool = False, p: float | None = None, ci: float = 0.95,
              auto_scale: bool = True, labels: bool = True, *, legacy: bool = False, ax=None):
    """Hill plot (evir ``hill``): estimate against the number of order
    statistics k, with the threshold on the top axis."""
    from .eda import hill
    h = hill(data, option=option, start=start, end=end, p=p, ci=ci, legacy=legacy)
    if option == "quantile":
        ylabel = f"Quantile, p = {p:g}"
    else:
        ylabel = option + (f" (CI, p = {ci:g})" if ci else "")
    lo, hi = (h["lower"], h["upper"]) if ci and option != "quantile" else (None, None)
    return _sweep_plot(ax, h["k"], h["estimate"], lo, hi, h["threshold"], reverse=reverse,
                       auto_scale=auto_scale, labels=labels, xlabel="Order Statistics",
                       ylabel=ylabel)


def plot_shape(data, models: int = 30, start: int = 15, end: int = 500, reverse: bool = True,
               ci: float = 0.95, auto_scale: bool = True, labels: bool = True, *,
               legacy: bool = False, ax=None):
    """GPD shape estimate against the number of exceedances (evir ``shape``)."""
    from .tails import shape
    d = shape(data, models=models, start=start, end=end, ci=ci, legacy=legacy)
    lo, hi = (d["lower"], d["upper"]) if ci else (None, None)
    return _sweep_plot(ax, d["exceedances"], d["shape"], lo, hi, d["threshold"],
                       reverse=reverse, auto_scale=auto_scale, labels=labels,
                       xlabel="Exceedances",
                       ylabel="Shape (xi)" + (f" (CI, p = {ci:g})" if ci else ""))


def plot_quant(data, p: float = 0.99, models: int = 30, start: int = 15, end: int = 500,
               reverse: bool = True, ci: float = 0.95, auto_scale: bool = True,
               labels: bool = True, *, legacy: bool = False, ax=None):
    """GPD tail quantile against the number of exceedances (evir ``quant``)."""
    from .tails import quant
    d = quant(data, p=p, models=models, start=start, end=end, ci=ci, legacy=legacy)
    lo, hi = (d["lower"], d["upper"]) if ci else (None, None)
    return _sweep_plot(ax, d["exceedances"], d["qest"], lo, hi, d["threshold"],
                       reverse=reverse, auto_scale=auto_scale, labels=labels,
                       xlabel="Exceedances",
                       ylabel=f"{p:g} Quantile" + (f" (CI, p = {ci:g})" if ci else ""))


def plot_exindex(data, block, start: int = 5, end: int | None = None, reverse: bool = False,
                 auto_scale: bool = True, labels: bool = True, *, legacy: bool = False,
                 ax=None):
    """Extremal index estimates against K, the number of blocks with an
    exceedance (evir ``exindex``)."""
    from .eda import exindex
    d = exindex(data, block, start=start, end=end, legacy=legacy)
    block_label = block if isinstance(block, str) else f"{block}"
    return _sweep_plot(ax, d["K"], d["theta"], None, None, d["un"], reverse=reverse,
                       auto_scale=auto_scale, labels=labels, xlabel="K",
                       ylabel=f"theta (block = {block_label})" if labels else "")


def plot_records(data, conf_level: float = 0.95, labels: bool = True, ax=None):
    """Record development against the expected number of records under iid
    sampling (evir ``records``)."""
    from .eda import records
    d = records(data, conf_level=conf_level)
    ax = _get_ax(ax)
    trial = np.arange(1, int(d["trial"].max()) + 1)
    h = np.cumsum(1.0 / trial)
    se = np.sqrt(h - np.cumsum(1.0 / trial ** 2))
    z = stats.norm.ppf(0.5 + conf_level / 2)
    ax.plot(d["trial"], d["number"], **_PTS)
    ax.plot(trial, h, color="k", lw=1)
    ax.plot(trial, h + z * se, color="k", lw=1, ls="--")
    ax.plot(trial, np.maximum(h - z * se, 1), color="k", lw=1, ls="--")
    ax.set_xscale("log")
    if labels:
        ax.set_xlabel("Trial")
        ax.set_ylabel("Records")
    return ax


def plot_acf(x, lag_max: int = 20, conf: float = 0.95, ax=None, title: str | None = None):
    """Autocorrelation bars with R's white-noise bands ``± z / sqrt(n)``."""
    a = _acf(x, lag_max)
    ax = _get_ax(ax)
    ax.vlines(np.arange(a.size), 0, a, color="k")
    ax.axhline(0, color="k", lw=0.8)
    band = stats.norm.ppf((1 + conf) / 2) / math.sqrt(np.asarray(x).size)
    for b in (band, -band):
        ax.axhline(b, ls="--", color="tab:blue", lw=1)
    ax.set_xlabel("Lag")
    ax.set_ylabel("ACF")
    if title:
        ax.set_title(title)
    return ax


def _scatter_lowess(ax, y, ylabel):
    ax = _get_ax(ax)
    idx = np.arange(1, y.size + 1)
    ax.plot(idx, y, **_PTS)
    lx, ly = lowess(idx, y)
    ax.plot(lx, ly, color="k", lw=1)
    ax.set_xlabel("Ordering")
    ax.set_ylabel(ylabel)
    return ax


def _qq_exp(ax, y, title=None):
    from .eda import qplot
    ax = _get_ax(ax)
    q = qplot(y)
    ax.plot(q.x, q.y, **_PTS)
    ax.axline((0.0, q.intercept), slope=q.slope, color="k", lw=1)
    ax.set_xlabel("Ordered Data")
    ax.set_ylabel("Exponential Quantiles")
    if title:
        ax.set_title(title)
    return ax


def _spikes(ax, times, values, title=None):
    ax.vlines(times, 0, values, color="k", lw=0.8)
    ax.set_ylabel("value")
    if title:
        ax.set_title(title)


def plot_decluster(series, run: float):
    """evir's ``decluster(picture = TRUE)``: the exceedances and their gaps
    before and after declustering (2 × 2 figure)."""
    from .utils import as_series, decluster, time_gaps, time_ordered
    s = time_ordered(as_series(series), "series")
    new = decluster(s, run)
    fig, axs = _plt().subplots(2, 2, figsize=(9, 7))
    _spikes(axs[0, 0], s.index, s.to_numpy(), "Original exceedances")
    _qq_exp(axs[0, 1], time_gaps(s.index), "Gaps")
    _spikes(axs[1, 0], new.index, new.to_numpy(), f"Declustered (run = {run:g})")
    _qq_exp(axs[1, 1], time_gaps(new.index), "Gaps after declustering")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ GPD fits
def _gpd_view(fit):
    """data, threshold, xi, beta, p_less_thresh of a GPD-type fit (GPDFit,
    POTFit, or one margin of a GPDBivFit given as a SimpleNamespace)."""
    data = np.asarray(fit.data, dtype=float)
    return SimpleNamespace(data=data, threshold=float(fit.threshold),
                           xi=float(fit.par_ests["xi"]), beta=float(fit.par_ests["beta"]),
                           p_less=float(fit.p_less_thresh))


def _gpd_curve(v, kind, optlog, extend, labels, ax):
    if extend <= 1:
        raise ValueError("extend must be > 1")
    ax = _get_ax(ax)
    plotmin, plotmax = v.threshold, float(np.max(v.data)) * extend
    xx = np.linspace(0, 1, 1000)
    z = np.clip(qgpd(xx, v.xi, v.threshold, v.beta), plotmin, plotmax)
    sx = np.sort(v.data)
    ypoints = ppoints(sx.size)
    y = pgpd(z, v.xi, v.threshold, v.beta)
    if kind == "tail":
        alog = "xy" if optlog is None else optlog
        ypoints = (1 - v.p_less) * (1 - ypoints)
        y = (1 - v.p_less) * (1 - y)
        ylab = "1-F(x)"
        shape = v.xi
        scale = v.beta * (1 - v.p_less) ** v.xi
        location = (v.threshold - scale * ((1 - v.p_less) ** (-v.xi) - 1) / v.xi
                    if v.xi != 0 else v.threshold + scale * math.log(1 - v.p_less))
    else:
        alog = "x" if optlog is None else optlog
        if alog in ("xy", "yx"):
            raise ValueError("Double log plot of Fu(x-u) does not make much sense")
        ylab = "Fu(x-u)"
        shape, scale, location = v.xi, v.beta, v.threshold
    ok = y >= 0
    if "y" in alog:
        ok &= y > 0
    ax.plot(sx, ypoints, **_PTS)
    ax.plot(z[ok], y[ok], color="k", lw=1)
    if "x" in alog:
        ax.set_xscale("log")
    if "y" in alog:
        ax.set_yscale("log")
    ax.set_xlim(plotmin, plotmax)
    if labels:
        ax.set_xlabel(_log_label("x", "x" in alog))
        ax.set_ylabel(_log_label(ylab, "y" in alog))
    ax.evip_curve = dict(type=kind, plotmin=plotmin, plotmax=plotmax, alog=alog,
                         location=location, shape=shape, scale=scale)
    return ax


def tailplot(fit, optlog: str | None = None, extend: float = 1.5, labels: bool = True,
             ax=None):
    """Tail of the underlying distribution, ``1 − F(x)`` on log–log axes,
    with the fitted GPD tail (evir ``tailplot``). Works for :func:`gpd` and
    :func:`pot` fits. The x axis runs from the threshold to ``extend`` times
    the largest observation; ``ax.evip_curve`` holds evir's ``lastcurve``
    information (plot range, and the tail's GEV-type location/scale/shape)."""
    return _gpd_curve(_gpd_view(fit), "tail", optlog, extend, labels, ax)


def _residuals_gpd(v):
    e = (v.data - v.threshold) / v.beta
    return e if v.xi == 0 else np.log1p(v.xi * e) / v.xi


def plot_gpd(fit, which: str = "tail", optlog: str | None = None, extend: float = 1.5,
             labels: bool = True, ax=None):
    """evir ``plot.gpd``. ``which``: ``"excess"`` (excess distribution
    ``Fu(x − u)``), ``"tail"`` (see :func:`tailplot`), ``"residuals"``
    (scatter with lowess) or ``"qq"`` (exponential QQ-plot of residuals)."""
    v = _gpd_view(fit)
    if which in ("excess", "tail"):
        return _gpd_curve(v, which, optlog, extend, labels, ax)
    res = _residuals_gpd(v)
    if which == "residuals":
        return _scatter_lowess(ax, res, "Residuals")
    if which == "qq":
        return _qq_exp(ax, res)
    raise ValueError("which must be 'excess', 'tail', 'residuals' or 'qq'")


def _profile_overlay(ax, res, label):
    """evir's overlay of a profile likelihood on a tail plot: estimate and
    CI as vertical lines, the profile curve against a right-hand axis."""
    plotmax = ax.evip_curve["plotmax"]
    if res.estimate < plotmax:
        ax.axvline(res.estimate, ls="--", color="k", lw=1)
    for b in (res.lower, res.upper):
        if np.isfinite(b) and b < plotmax:
            ax.axvline(b, **_CI)
    if res.profile is None:
        return ax
    prof = res.profile[np.isfinite(res.profile["loglik"])]
    prof = prof.sort_values("x").drop_duplicates("x")
    lmax = res.max_loglik
    ax2 = ax.twinx()
    if "x" in ax.evip_curve["alog"]:
        ax2.set_xscale("log")
    if len(prof) >= 3:
        sx, sy = spline(prof["x"].to_numpy(), prof["loglik"].to_numpy(), n=200)
        ax2.plot(sx, sy, **_CI)
    ax2.set_ylim(lmax - stats.chi2.ppf(0.999, 1), lmax)
    ax2.set_xlim(ax.get_xlim())
    ax2.axhline(lmax - stats.chi2.ppf(res.conf, 1) / 2, **_CI)
    ax2.set_yticks(lmax - stats.chi2.ppf([0.95, 0.99], 1) / 2, ["95", "99"])
    ax2.set_ylabel(f"profile likelihood ({label})")
    return ax


def plot_gpd_q(fit, p: float, ci_type: str = "likelihood", ci_p: float = 0.95,
               like_num: int = 50, optlog: str | None = None, extend: float = 1.5, *,
               legacy: bool = False, ax=None):
    """Tail plot with the tail quantile (VaR) ``x_p`` and its confidence
    interval (evir: ``tailplot`` followed by ``gpd.q``). Returns
    ``(ax, CIResult)``."""
    from .tails import gpd_q
    ax = tailplot(fit, optlog=optlog, extend=extend, ax=ax)
    res = gpd_q(fit, p, ci_type=ci_type, ci_p=ci_p, like_num=like_num,
                xmax=ax.evip_curve["plotmax"], legacy=legacy)
    return _profile_overlay(ax, res, f"quantile {p:g}"), res


def plot_gpd_sfall(fit, p: float, ci_p: float = 0.95, like_num: int = 50,
                   optlog: str | None = None, extend: float = 1.5, *, legacy: bool = False,
                   ax=None):
    """Tail plot with the expected shortfall ``S_p`` and its profile-likelihood
    interval (evir: ``tailplot`` followed by ``gpd.sfall``). Returns
    ``(ax, CIResult)``."""
    from .tails import gpd_sfall
    ax = tailplot(fit, optlog=optlog, extend=extend, ax=ax)
    res = gpd_sfall(fit, p, ci_p=ci_p, like_num=like_num, xmax=ax.evip_curve["plotmax"],
                    legacy=legacy)
    return _profile_overlay(ax, res, f"shortfall {p:g}"), res


# ------------------------------------------------------------------ GEV fits
def plot_gev(fit, which: str = "residuals", ax=None):
    """evir ``plot.gev``: ``"residuals"`` (scatter with lowess) or ``"qq"``
    (exponential QQ-plot). Residuals are ``(1 + ξ (x − μ)/σ)^(−1/ξ)``, which
    are Exp(1) if the model fits."""
    pe = fit.par_ests
    mu, sigma = float(pe["mu"]), float(pe["sigma"])
    xi = float(pe["xi"]) if "xi" in pe.index else 0.0
    x = np.asarray(fit.data, dtype=float)
    res = (np.exp(-(x - mu) / sigma) if xi == 0
           else np.exp(-np.log1p(xi * (x - mu) / sigma) / xi))
    if which == "residuals":
        return _scatter_lowess(ax, res, "Residuals")
    if which == "qq":
        return _qq_exp(ax, res)
    raise ValueError("which must be 'residuals' or 'qq'")


def plot_rlevel_gev(fit, k_blocks: int = 20, conf: float = 0.95, which: str = "profile", *,
                    legacy: bool = False, ax=None):
    """Return level of a GEV fit with its profile-likelihood interval (evir
    ``rlevel.gev``). ``which="profile"``: the profile log-likelihood with the
    cut-off line and the estimate (evir's default); ``which="data"``: the
    block maxima with the return level and the interval as horizontal lines
    (evir's ``add = TRUE``). Returns ``(ax, CIResult)``."""
    from .bmax import rlevel_gev
    res = rlevel_gev(fit, k_blocks=k_blocks, conf=conf, legacy=legacy)
    ax = _get_ax(ax)
    if which == "profile":
        prof = res.profile[np.isfinite(res.profile["loglik"])]
        prof = prof.sort_values("x").drop_duplicates("x")
        cut = res.max_loglik - stats.chi2.ppf(0.9999, 1) / 2
        prof = prof[prof["loglik"] > cut]
        ax.plot(prof["x"], prof["loglik"], **_PTS)
        if len(prof) >= 3:
            sx, sy = spline(prof["x"].to_numpy(), prof["loglik"].to_numpy(), n=200)
            ax.plot(sx, sy, color="k", lw=1)
        ax.axhline(res.max_loglik - stats.chi2.ppf(conf, 1) / 2, color="k", lw=1)
        ax.axvline(res.estimate, color="k", lw=1)
        for b in (res.lower, res.upper):
            if np.isfinite(b):
                ax.axvline(b, **_CI)
        ax.set_xlabel(f"{k_blocks}-block return level")
        ax.set_ylabel("profile log-likelihood")
    elif which == "data":
        d = fit.data
        xs = d.index if isinstance(d, pd.Series) else np.arange(1, len(d) + 1)
        ax.plot(xs, np.asarray(d, float), **_PTS)
        ax.axhline(res.estimate, color="k", lw=1)
        for b in (res.lower, res.upper):
            if np.isfinite(b):
                ax.axhline(b, **_CI)
        ax.set_ylabel("block maximum")
    else:
        raise ValueError("which must be 'profile' or 'data'")
    return ax, res


# ------------------------------------------------------------------ pot fits
_POT_WHICH = ("points", "gaps", "gaps_qq", "gaps_acf", "residuals", "residuals_qq",
              "residuals_acf", "excess", "tail")


def plot_pot(fit, which: str = "points", optlog: str | None = None, extend: float = 1.5,
             ax=None):
    """evir ``plot.potd``. ``which``: ``"points"`` (the point process of
    exceedances), ``"gaps"``, ``"gaps_qq"``, ``"gaps_acf"`` (gaps between
    exceedances scaled by the intensity: Exp(1) and uncorrelated for a
    Poisson process), ``"residuals"``, ``"residuals_qq"``,
    ``"residuals_acf"`` (GPD residuals), or ``"excess"``/``"tail"`` (the GPD
    plots of :func:`plot_gpd`)."""
    if which not in _POT_WHICH:
        raise ValueError(f"which must be one of {_POT_WHICH}")
    if which in ("excess", "tail"):
        return plot_gpd(fit, which, optlog=optlog, extend=extend, ax=ax)
    if which == "points":
        ax = _get_ax(ax)
        _spikes(ax, fit.data.index, fit.data.to_numpy())
        ax.set_xlabel(f"Point process of {fit.n_exceed} exceedances of threshold "
                      f"{fit.threshold:.3g}")
        return ax
    y = fit.gaps() if which.startswith("gaps") else fit.residuals()
    label = "Gaps" if which.startswith("gaps") else "Residuals"
    if which.endswith("_qq"):
        return _qq_exp(ax, y)
    if which.endswith("_acf"):
        return plot_acf(y, 20, ax=ax, title=label)
    return _scatter_lowess(ax, y, label)


# ------------------------------------------------------------------ bivariate
def _biv_margin(fit, i):
    lam = fit.lambda1 if i == 1 else fit.lambda2
    return SimpleNamespace(data=fit.data1 if i == 1 else fit.data2,
                           threshold=fit.u1 if i == 1 else fit.u2,
                           par_ests=fit.par_ests1 if i == 1 else fit.par_ests2,
                           p_less_thresh=1 - lam)


def _biv_grid(fit, extend, legacy):
    """P(X > x), P(Y > y), P(X > x, Y > y) and F(x, y) on evir's 200 × 200 grid
    (vectorised version of :func:`interpret_gpdbiv`)."""
    xx = np.linspace(fit.u1, extend * np.max(fit.data1), 200)
    yy = np.linspace(fit.u2, extend * np.max(fit.data2), 200)
    a = fit.alpha
    xi1, s1 = (float(v) for v in fit.par_ests1.iloc[:2])
    xi2, s2 = (float(v) for v in fit.par_ests2.iloc[:2])

    def tail(v, u, lam, xi, sig):
        t = 1 + xi * (v - u) / sig
        with np.errstate(divide="ignore", invalid="ignore"):
            if legacy:
                return lam * t ** (-1 / xi)
            if xi == 0:
                return lam * np.exp(-(v - u) / sig)
            return np.where(t > 0, lam * np.exp(-np.log(np.where(t > 0, t, 1)) / xi), 0.0)

    p1 = tail(xx, fit.u1, fit.lambda1, xi1, s1)[:, None]
    p2 = tail(yy, fit.u2, fit.lambda2, xi2, s2)[None, :]
    v = (p1 ** (1 / a) + p2 ** (1 / a)) ** a  # V(1/p1, 1/p2)
    if legacy:  # evir: 1 − F1 − F2 + (1 − V)
        surv = 1 - (1 - p1) - (1 - p2) + (1 - v)
        joint = 1 - v
    else:
        surv = np.maximum(p1 + p2 - v, 0.0)
        joint = 1 - v
    return xx, yy, joint, surv


def plot_gpdbiv(fit, which: str = "survival", extend: float = 1.1, n_contours: int = 15, *,
                legacy: bool | None = None, ax=None):
    """evir ``plot.gpdbiv``. ``which``: ``"data"`` (the exceedances of each
    margin, joint exceedances in red; returns a Figure), ``"joint"``
    (contours of the bivariate distribution function above the thresholds),
    ``"survival"`` (contours of P(X > x, Y > y)), ``"tail1"``/``"tail2"``
    (tail plot of a margin)."""
    legacy = fit.legacy if legacy is None else legacy
    if which == "data":
        fig, axs = _plt().subplots(2, 1, figsize=(7, 7))
        for a, d, dl, name in ((axs[0], fit.data1, fit.delta1, "Marginal1"),
                               (axs[1], fit.data2, fit.delta2, "Marginal2")):
            idx = np.arange(1, d.size + 1)
            a.plot(idx[~dl], d[~dl], **_PTS)
            a.plot(idx[dl], d[dl], **{**_PTS, "mec": "tab:red"})
            a.set_title(name)
            a.set_xlabel("Index")
        fig.tight_layout()
        return fig
    if which in ("tail1", "tail2"):
        ax = tailplot(_biv_margin(fit, int(which[-1])), ax=ax)
        ax.set_title(f"Marginal{which[-1]}")
        return ax
    if which not in ("joint", "survival"):
        raise ValueError("which must be 'data', 'joint', 'survival', 'tail1' or 'tail2'")
    xx, yy, joint, surv = _biv_grid(fit, extend, legacy)
    z = joint if which == "joint" else surv
    ax = _get_ax(ax)
    cs = ax.contour(xx, yy, z.T, levels=n_contours, colors="k", linewidths=0.8)
    ax.clabel(cs, fontsize=7, fmt="%.3g")
    ax.set_title("Joint" if which == "joint" else "Survival")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    return ax
