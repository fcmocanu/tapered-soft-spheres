"""Fig. 3: S(Q) and g(x) of the three models, from LAMMPS data/dump files.

usage: plot_fig3.py OUT MODEL:GLOB [MODEL:GLOB ...]   (MODEL = poly, m2, minf)
       plot_fig3.py OUT --from OLD.npz                  (redraw from the curves an earlier run saved in OLD.npz,
                                                         e.g. on the workstation from CSD3's figures; Felix, 13 Oct)

x is pair-scaled by default, x = r_ij / r_c,ij with r_c,ij = 1.25 sigma_ij (the paper's definition, for both the
liquid and the minima; Felix, 30 Sep). --x total gives the total g(r) against r / 1.25 instead.
2 Oct: one legend (panel b), Dark2 colours in both panels, dashed line at Q = 7 (the q of F_s), g(x) from x = 0.6.
"""
import argparse
import glob
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figlib as fl  # noqa: E402
import structure as st  # noqa: E402

LABEL = {"poly": r"$m = 2$ (poly)", "m2": r"$m = 2$", "minf": r"$m = \mathsf{\infty}$"}
DARK = {"poly": "#1b9e77", "m2": "#d95f02", "minf": "#7570b3"}      # the draft's colours (Dark2), both panels
ORDER = ["poly", "m2", "minf"]

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("out")
ap.add_argument("specs", nargs="*")
ap.add_argument("--from", dest="src", default=None, help="redraw from an earlier OUT.npz (no configurations needed)")
ap.add_argument("--qmax", type=float, default=15.0)
ap.add_argument("--xmin", type=float, default=0.6, help="lower x limit of the g(x) panel")
ap.add_argument("--xmax", type=float, default=2.0)
ap.add_argument("--qline", type=float, default=7.0, help="Q of the dashed line on S(Q) (the q of F_s); 0 = none")
ap.add_argument("--nq", type=int, default=150)
ap.add_argument("--every", type=int, default=1)
ap.add_argument("--x", choices=["pair", "total"], default="pair",
                help="pair (default, the paper's definition, Felix 30 Sep): x = r_ij / r_c,ij, each pair scaled by its own "
                     "cutoff; total: x = r / (1.25 sigma) with the total g(r) (what the draft's Fig. 3 panel appears to show)")
ap.add_argument("--smooth", type=float, default=0.0,
                help="Gaussian smoothing of g(x), standard deviation in x units (e.g. 0.015; bins are 0.008 wide)")
ap.add_argument("--smooth-q", type=float, default=0.0,
                help="Gaussian smoothing of S(Q), standard deviation in Q units (e.g. 0.15; bins are 0.1 wide)")
ap.add_argument("--no-letters", action="store_true", help="omit the (a), (b) panel labels")
a = ap.parse_args()
from scipy.ndimage import gaussian_filter1d  # noqa: E402


def smooth(y, sd, dx):
    return gaussian_filter1d(np.nan_to_num(y), sd / dx, mode="nearest") if sd > 0 else y

res = {}
if a.src:                                               # keys <model>_<Q|S|x|g|n>, as written below
    d = np.load(a.src)
    for key in d.files:
        m, k = key.rsplit("_", 1)
        res.setdefault(m, {})[k] = d[key]
elif not a.specs:
    sys.exit("give MODEL:GLOB specs or --from OLD.npz")
for spec in a.specs:
    m, g = spec.split(":", 1)
    files = sorted(glob.glob(g))[::a.every]
    if not files:
        sys.exit(f"no files for {spec}")
    r, gr, Q, S = st.analyse(files, 1.25 * a.xmax + 0.5, a.qmax, 0.1, a.nq)
    if a.x == "total":
        x, gx = r / 1.25, gr
    else:
        x, gx = st.gx(files, xmax=a.xmax)
    gx = smooth(gx, a.smooth, x[1] - x[0])
    S = smooth(S, a.smooth_q, Q[1] - Q[0])
    res[m] = dict(Q=Q, S=S, x=x, g=gx, n=len(files))
    ok = Q > 3
    print(f"{m:5s} {len(files):4d} configurations: S(Q) peak {Q[ok][np.argmax(S[ok])]:.2f} "
          f"(height {S[ok].max():.2f}); g(x) peak x = {x[np.nanargmax(gx)]:.3f} (height {np.nanmax(gx):.2f})")

fl.style()
fig, ax = fl.panels(2, sharex=False)                    # print size, golden panels (figlib.style)
for m in [k for k in ORDER if k in res] + [k for k in res if k not in ORDER]:
    r = res[m]
    ax[0].plot(r["Q"], r["S"], color=DARK.get(m), label=LABEL.get(m, m))
    ax[1].plot(r["x"], r["g"], color=DARK.get(m), label=LABEL.get(m, m))
if a.qline > 0:
    ax[0].axvline(a.qline, ls="--", lw=0.6, color="0.4", zorder=0)
ax[1].axhline(1.0, color="black", ls="--", lw=0.9)
ax[0].set_xlim(0, a.qmax); ax[0].set_ylim(bottom=0)
ax[1].set_xlim(a.xmin, a.xmax)
ax[1].set_ylim(0, 1.18 * max(np.nanmax(r["g"][r["x"] >= a.xmin]) for r in res.values()))  # clear of the (b) label
ax[0].set_xlabel(r"$Q\ (\sigma^{-1})$"); ax[0].set_ylabel(r"$S(Q)$")
ax[1].set_xlabel(r"$x$"); ax[1].set_ylabel(r"$g(x)$")
fl.clean(ax)
for i, k in enumerate(ax):
    if not a.no_letters:
        fl.letter(k, i, x=0.03)
ax[1].legend(frameon=False, loc="upper right")  # one legend: the same models in both panels
fl.tight(fig)
for ext in ("png", "pdf"):
    fig.savefig(f"{a.out}.{ext}", dpi=300)
np.savez(f"{a.out}.npz", **{f"{m}_{k}": v for m, r in res.items() for k, v in r.items()})
print(f"wrote {a.out}.png/.pdf/.npz")
