#!/usr/bin/env python3
"""Figures 1 and 2 of the paper (no simulation data), in one call, in the paper style of the other figures
(figlib: one JCP column, golden-ratio panels, 9 pt Helvetica, Dark2 model colours, PDF).

Fig. 1 (OUTDIR/fig01.EXT): tanh(kappa T(x)) vs x = r/r_c for kappa = 2, 4, 8 (viridis colour map);
       m = 2, T = (1 - x^2)^2, solid; m = inf, T = exp(x / (2(x - 1))), dashed.
Fig. 2 (OUTDIR/fig02.EXT): (a) V(x) of the tapered m = 2 potential for kappa = 4, 6, 8 (viridis, dashed)
       against the polynomially truncated reference (black, solid); (b) at kappa = 6:
       poly (solid), m = 2 and m = inf (dashed), model colours as in the other figures.
       --contacts adds (c) the contact stiffness V'' - V'/r (used in the new mechanism figure).
All at sigma_ij = 1. Draft layout: Fig. 1 x in [0, 1]; Fig. 2 panels stacked, x in [0.8, 1], linear V.
--fig 1 or --fig 2 draws only one; --kappa replaces both kappa lists; --logy puts Fig. 2 on a log axis,
--cols puts its panels side by side.
Usage: plot_potential.py OUTDIR [--ext pdf] [--fig 1 2] [--kappa ...] [--contacts] [--logy] [--cols]
"""
import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import figlib as fl  # noqa: E402
from potential import pair, XCUT, KAPPA  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("outdir")
ap.add_argument("--ext", default="pdf")
ap.add_argument("--fig", type=int, nargs="+", choices=(1, 2), default=[1, 2])
ap.add_argument("--kappa", type=float, nargs="+", default=None,
                help="kappa values for both figures (draft: 2 4 8 in Fig. 1, 4 6 8 in Fig. 2a)")
ap.add_argument("--logy", action="store_true", help="Fig. 2 on a log V axis (shows the tail near r_c)")
ap.add_argument("--contacts", action="store_true")
ap.add_argument("--cols", action="store_true", help="panels side by side (default: stacked, as in the draft)")
a = ap.parse_args()
fl.style()
os.makedirs(a.outdir, exist_ok=True)
DASH = (0, (4, 2))
LW = 1.4


def kcolours(kappas):
    vir = matplotlib.colormaps["viridis"]
    return {k: vir(v) for k, v in zip(kappas, np.linspace(0.2, 0.8, len(kappas)))}


def fig1():
    kappas = a.kappa or [2, 4, 8]
    kcol = kcolours(kappas)
    x = np.linspace(0.0, 0.99999, 2000)
    fig, ax = plt.subplots(figsize=(fl.PANEL_W, fl.PANEL_H))
    for kap in kappas:
        ax.plot(x, np.tanh(kap * (1 - x ** 2) ** 2), color=kcol[kap], lw=LW, label=rf"$m = 2,\ \kappa = {kap:g}$")
        with np.errstate(over="ignore", divide="ignore"):
            ax.plot(x, np.tanh(kap * np.exp(x / (2 * (x - 1)))), color=kcol[kap], lw=LW, ls=DASH,
                    label=rf"$m = \mathsf{{\infty}},\ \kappa = {kap:g}$")
    ax.set_xlabel(r"$x$"); ax.set_ylabel(r"$\tanh[\kappa\,T_m(x)]$")
    ax.set_xlim(0, 1.0); ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, loc="lower left", handlelength=2.2, labelspacing=0.25)
    return fig, [ax]


def fig2():
    kappas = a.kappa or [4, 6, 8]
    kcol = kcolours(kappas)
    x = np.linspace(0.6, 0.99999, 2000)
    r, one = x * XCUT, np.ones_like(x)
    fig, axes = fl.panels(3 if a.contacts else 2, cols=a.cols)          # draft: (a) over (b)
    axes[0].plot(x, pair("poly", r, one)[0], color="black", lw=LW, label=fl.LABELS["poly"])
    for kap in kappas:
        axes[0].plot(x, pair("m2", r, one, kappa=kap)[0], color=kcol[kap], lw=LW, ls=DASH,
                     label=rf"$m = 2,\ \kappa = {kap:g}$")
    for m in ("poly", "m2", "minf"):
        V, d1, d2 = pair(m, r, one)
        lab = fl.LABELS[m] if m == "poly" else fl.LABELS[m][:-1] + rf",\ \kappa = {KAPPA:g}$"
        kw = dict(color=fl.COLORS[m], lw=LW, ls="-" if m == "poly" else DASH, label=lab)
        axes[1].plot(x, V, **kw)
        if a.contacts:
            axes[2].plot(x, d2 - d1 / r, **kw)
    for k, ax in enumerate(axes):
        ax.set_xlim(0.8, 1.0)
        if k < 2:
            if a.logy:
                ax.set_yscale("log"); ax.set_ylim(1e-4, 1)
            else:
                ax.set_ylim(-0.1, 0.6); ax.axhline(0, color="black", lw=0.6, ls=(0, (3, 2)))
            ax.set_ylabel(r"$V(x)$")
        else:
            ax.set_yscale("log"); ax.set_ylim(1e-2, 800); ax.set_ylabel(r"$V'' - V'/r$")
        if a.cols or ax is axes[-1]:
            ax.set_xlabel(r"$x$")
        fl.letter(ax, k, x=0.1)
        ax.legend(frameon=False, loc="upper right", handlelength=2.2, labelspacing=0.25)
    return fig, axes


for n in a.fig:
    fig, axes = (fig1 if n == 1 else fig2)()
    fl.clean(axes)
    fl.tight(fig)
    if n == 2 and not a.cols:
        fig.subplots_adjust(hspace=0.08)
    out = os.path.join(a.outdir, f"fig{n:02d}.{a.ext}")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(out)
