#!/usr/bin/env python3
"""Figure 9: inherent-structure energies per particle, for several models, system sizes and
parent temperatures.

Each SPEC is  file.npz|X[|panel]  (is_summary.py output): X is the value on the horizontal axis
(N, or T_p), panel an optional panel name (e.g. "N" or "Tp") to put size and temperature series
side by side. Colours follow the model; at each X the models sit side by side.

Styles
  violin (default)  distributions with medians (the draft's Fig. 9), categorical X
  mean              <E_IS>/N with standard errors vs X (log axis with --logx), lines per model
The paper's Fig. 9 is m = inf only, as in the preprint (Felix, 15 Oct). With all three models on one
absolute axis, m = inf sits at about half the E_IS/N of m = 2 and poly: its taper removes about half
of the pair energy in the first shell.
--relative subtracts each model's median at the first X of the panel, to compare the N dependence.

Usage
  plot_eis.py fig09.png "results/rho1_N1500_m2.npz|1500|N" "results/rho1_N1500_minf.npz|1500|N" \\
      "results/rho1_N3000_m2.npz|3000|N" ... "results/Tp0.06_N1500_minf.npz|0.06|Tp" ...
Prints mean, median, standard deviation and N * variance for each ensemble.
"""
import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figlib as fl  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("out")
ap.add_argument("specs", nargs="+")
ap.add_argument("--style", default="violin", choices=("violin", "mean"))
ap.add_argument("--rho", type=float, default=None)
ap.add_argument("--logx", action="store_true")
ap.add_argument("--relative", action="store_true",
                help="plot E_IS/N minus each model's median at the first X of the panel, so the "
                     "models share one axis (their absolute energies differ by ~2x by construction)")
ap.add_argument("--cols", action="store_true", help="panels side by side (default: stacked, as in the draft)")
a = ap.parse_args()

fl.style()
rows = []
for s in a.specs:
    f, *rest = s.split("|")
    e = fl.Ensemble(f, rho=a.rho, reduced=False)
    x = float(rest[0]) if rest and rest[0] else float(e.N)
    panel = rest[1] if len(rest) > 1 else "N"
    rows.append((panel, x, e))
panels = list(dict.fromkeys(p for p, _, _ in rows))
xlab = {"N": r"$N$", "Tp": r"$T_p$"}
fig, axes = fl.panels(len(panels), cols=a.cols, sharex=False)     # N and T_p axes differ
# the draft's Fig. 9: one model, seaborn's desaturated rocket crimson with grey outlines; several models: their colours
EDGE = "#444444"
face = lambda m: "#b43058" if len({e.model for _, _, e in rows}) == 1 else fl.COLORS.get(m, fl.INK)
print(f"{'panel':5s} {'model':6s} {'X':>8s} {'N':>6s} {'n_IS':>5s} {'mean':>9s} {'median':>9s} {'std':>9s} {'N var':>8s}")
for ax, pn in zip(axes, panels):
    sel = [(x, e) for p, x, e in rows if p == pn]
    xs = sorted({x for x, _ in sel})
    models = list(dict.fromkeys(e.model for _, e in sel))
    off = {m: (k - (len(models) - 1) / 2) * 0.8 / max(len(models), 1) for k, m in enumerate(models)}
    for m in models:
        pts = sorted([(x, e) for x, e in sel if e.model == m], key=lambda p: p[0])
        ref = np.median(pts[0][1].col("epot")) if a.relative else 0.0
        mu, se = [], []
        for x, e in pts:
            E = e.col("epot") - ref
            mu.append(E.mean()); se.append(E.std(ddof=1) / np.sqrt(len(E)))
            print(f"{pn:5s} {m:6s} {x:8g} {e.N:6d} {e.n:5d} {E.mean():9.5f} {np.median(E):9.5f} "
                  f"{E.std(ddof=1):9.2e} {e.N * E.var(ddof=1):8.4f}")
            if a.style == "violin":       # as the draft's Fig. 9: filled body, box plot inside, white median
                pos = xs.index(x) + off[m]
                v = ax.violinplot([E], positions=[pos], widths=0.8 / len(models), showextrema=False)
                for b in v["bodies"]:
                    b.set_facecolor(face(m)); b.set_edgecolor(EDGE); b.set_linewidth(0.6); b.set_alpha(1)
                q1, med, q3 = np.percentile(E, [25, 50, 75])
                w0, w1 = E[E >= q1 - 1.5 * (q3 - q1)].min(), E[E <= q3 + 1.5 * (q3 - q1)].max()
                ax.plot([pos, pos], [w0, w1], color=EDGE, lw=0.6)
                ax.plot([pos, pos], [q1, q3], color=EDGE, lw=2.5, solid_capstyle="butt")
                ax.plot(pos, med, "o", ms=2.2, mfc="white", mec="none")
        if a.style == "mean":
            X = [x for x, _ in pts]
            ax.errorbar(X, mu, yerr=se, fmt="o-", color=pts[0][1].color, ms=4, capsize=1.5, label=fl.LABELS.get(m, m))
        else:
            ax.plot([], [], "s", color=face(m), ms=6, label=fl.LABELS.get(m, m))
    if a.style == "violin":
        ax.set_xticks(range(len(xs))); ax.set_xticklabels([f"{x:g}" for x in xs])
    elif a.logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlab.get(pn, pn))
    ax.set_ylabel(r"$E_{\rm IS}/N - {\rm median}$ (first " + xlab.get(pn, pn) + ")" if a.relative else r"$E_{\rm IS}/N$")
    if len(models) > 1 or a.style == "mean":
        ax.legend(frameon=False)
    if len(panels) > 1:
        fl.letter(ax, list(axes).index(ax))
fl.clean(axes)
fl.tight(fig)
fig.savefig(a.out, dpi=300)
