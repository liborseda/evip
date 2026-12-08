"""Regenerate docs/images/gallery.png (one panel per evip plot):
    python scripts/make_gallery.py docs/images"""
import sys, time, warnings
warnings.simplefilter("ignore")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from evip import gev, gpd, gpdbiv, load_dataset, pot
from evip import plot as P
out = sys.argv[1]
danish = load_dataset("danish"); bmw = load_dataset("bmw"); sie = load_dataset("siemens")
fit = gpd(danish, 10); pf = pot(-bmw, 0.025, run=5); gf = gev(-bmw, "semester")
bv = gpdbiv(-bmw, -sie, ne1=100, ne2=100)
jobs = {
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
for ax, (k, f) in zip(axs.flat, jobs.items()):
    t = time.time()
    try:
        f(ax); ax.set_title(k, loc="left", fontsize=9, color="tab:blue")
    except Exception as e:
        print("FAIL", k, type(e).__name__, e)
    if time.time() - t > 2: print("slow", k, round(time.time() - t, 1))
axs.flat[-1].remove(); fig.tight_layout(); fig.savefig(out + "/gallery.png", dpi=45)
print("done")
