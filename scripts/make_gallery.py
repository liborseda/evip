"""Regenerate docs/images/gallery.png, one panel per evip plot:

    python scripts/make_gallery.py docs/images
"""

import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from evip import gev, gpd, gpdbiv, load_dataset, pot
from evip import plot as P


def main(out_dir):
    warnings.simplefilter("ignore")  # partial final blocks and the like
    danish, bmw, siemens = (load_dataset(n) for n in ("danish", "bmw", "siemens"))
    fit, pf = gpd(danish, 10), pot(-bmw, 0.025, run=5)
    gf, bv = gev(-bmw, "semester"), gpdbiv(-bmw, -siemens, ne1=100, ne2=100)
    panels = {
        "emplot": lambda ax: P.plot_emplot(danish, alog="xy", ax=ax),
        "meplot": lambda ax: P.plot_meplot(danish, ax=ax),
        "qplot": lambda ax: P.plot_qplot(danish, threshold=10, ax=ax),
        "hill": lambda ax: P.plot_hill(danish, option="xi", end=500, ax=ax),
        "records": lambda ax: P.plot_records(danish, ax=ax),
        "exindex": lambda ax: P.plot_exindex(-bmw, "quarter", ax=ax),
        "shape": lambda ax: P.plot_shape(danish, end=600, ax=ax),
        "quant": lambda ax: P.plot_quant(danish, p=0.999, end=600, ax=ax),
        "tail": lambda ax: P.tailplot(fit, ax=ax),
        "excess": lambda ax: P.plot_gpd(fit, "excess", ax=ax),
        "gpdres": lambda ax: P.plot_gpd(fit, "residuals", ax=ax),
        "gpdq": lambda ax: P.plot_gpd_q(fit, 0.999, ax=ax),
        "sfall": lambda ax: P.plot_gpd_sfall(fit, 0.999, ax=ax),
        "gevres": lambda ax: P.plot_gev(gf, "residuals", ax=ax),
        "gevqq": lambda ax: P.plot_gev(gf, "qq", ax=ax),
        "rlevel": lambda ax: P.plot_rlevel_gev(gev(load_dataset("nidd.annual")), 100, ax=ax),
        "potpts": lambda ax: P.plot_pot(pf, "points", ax=ax),
        "potgaps": lambda ax: P.plot_pot(pf, "gaps", ax=ax),
        "potacf": lambda ax: P.plot_pot(pf, "residuals_acf", ax=ax),
        "pottail": lambda ax: P.plot_pot(pf, "tail", ax=ax),
        "bvsurv": lambda ax: P.plot_gpdbiv(bv, "survival", ax=ax),
        "bvjoint": lambda ax: P.plot_gpdbiv(bv, "joint", ax=ax),
        "bvtail": lambda ax: P.plot_gpdbiv(bv, "tail2", ax=ax),
    }
    fig, axs = plt.subplots(6, 4, figsize=(20, 26))
    for ax, (name, draw) in zip(axs.flat, panels.items()):
        draw(ax)
        ax.set_title(name, loc="left", fontsize=9, color="tab:blue")
    axs.flat[-1].remove()
    fig.tight_layout()
    fig.savefig(Path(out_dir) / "gallery.png", dpi=45)


if __name__ == "__main__":
    main(sys.argv[1])
