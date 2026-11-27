#!/usr/bin/env python3
"""Cumulative DOS vs omega/omega_D, keeping modes with PR*N-1 > eps, for two models.

Left:  F(omega) filtered (solid, 16-84% bootstrap band over IS) and unfiltered (dashed),
       Debye level (omega/omega_D)^3 (dotted), first transverse phonon
       omega_0 = 2 pi c_T / L (vertical), power-law fit drawn on the data in the fit window.
Right: F / (omega/omega_D)^4.
Usage: plot_filtered_F.py OUT.png m2.npz minf.npz [--eps 1] [--fit 0.3 0.6]
       [--wD 8.02 7.79] [--cT 1.814 1.760]      (fit window given in omega)
"""
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("m2"); ap.add_argument("minf")
ap.add_argument("--eps", type=float, default=1.0)
ap.add_argument("--wD", type=float, nargs=2, default=(8.02, 7.79))
ap.add_argument("--cT", type=float, nargs=2, default=(1.814, 1.760))
ap.add_argument("--fit", type=float, nargs=2, default=(0.3, 0.6))
ap.add_argument("--fitx", type=float, nargs=2, default=None, help="fit window in omega/omega_D (overrides --fit)")
ap.add_argument("--rho", type=float, default=1.0)
a = ap.parse_args()

plt.rcParams.update({"font.size": 11, "axes.edgecolor": "black", "axes.labelcolor": "black",
                     "xtick.color": "black", "ytick.color": "black"})
spec = [("m2", a.m2, "m = 2", "#d95926", a.wD[0], a.cT[0]),
        ("minf", a.minf, "m = ∞", "#2a78d6", a.wD[1], a.cT[1])]
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2))
rng = np.random.default_rng(0)
xg = np.logspace(np.log10(4e-3), np.log10(0.4), 240)          # omega / omega_D

for key, fn, lab, col, wD, cT in spec:
    d = np.load(fn, allow_pickle=True)
    N = int(d["N"])
    W = [x.astype(float) / wD for x in d["W"]]                   # reduced frequencies
    Y = [x.astype(float) * N - 1 for x in d["PR"]]
    ntot = sum(len(w) for w in W)

    def Fcurve(idx, eps):
        w = np.concatenate([W[i] for i in idx]); y = np.concatenate([Y[i] for i in idx])
        return np.searchsorted(np.sort(w[y > eps]), xg) / len(w)

    F = Fcurve(range(len(W)), a.eps)
    F0 = Fcurve(range(len(W)), -1.0)
    boot = np.array([Fcurve(rng.integers(len(W), size=len(W)), a.eps) for _ in range(200)])
    lo, hi = np.percentile(boot, [16, 84], axis=0)
    ok = F * ntot >= 3
    ok0 = F0 * ntot >= 3
    okb = ok & (lo > 0)

    ax[0].fill_between(xg[okb], lo[okb], hi[okb], color=col, alpha=0.18, lw=0)
    ax[0].loglog(xg[ok], F[ok], color=col, lw=2.2, label=lab)
    ax[0].loglog(xg[ok0], F0[ok0], color=col, lw=1.8, ls=(0, (4, 2.5)))

    # power-law fit on the filtered, mode-resolved F, drawn on top of the data
    w = np.concatenate(W); y = np.concatenate(Y)
    ws = np.sort(w[y > a.eps]); Fw = np.arange(1, len(ws) + 1) / len(w)
    x0, x1 = (a.fitx if a.fitx else (a.fit[0] / wD, a.fit[1] / wD))
    s = (ws > x0) & (ws < x1)
    p = np.polyfit(np.log(ws[s]), np.log(Fw[s]), 1)
    xx = np.array([x0, x1])
    ax[0].loglog(xx, np.exp(np.polyval(p, np.log(xx))), color="#1a1a19", lw=2.0, ls=(0, (1.5, 1.5)))
    xm = np.sqrt(x0 * x1)
    ax[0].annotate(rf"$\omega^{{{p[0]:.2f}}}$", (xm, np.exp(np.polyval(p, np.log(xm)))),
                   xytext=(-6, 4) if key == "minf" else (6, -4), textcoords="offset points",
                   ha="right" if key == "minf" else "left", va="bottom" if key == "minf" else "top",
                   fontsize=11, color=col)

    # first transverse phonon omega_0 = 2 pi c_T / L (12-fold degenerate), in omega_D units
    w0 = 2 * np.pi * cT / (N / a.rho) ** (1 / 3) / wD
    for k in (0, 1):
        ax[k].axvline(w0, color=col, lw=1.6, ls=(0, (1, 2)))

    m = ok & (xg > 0.03)
    mb = m & (lo > 0)
    ax[1].loglog(xg[m], F[m] / xg[m] ** 4, color=col, lw=2.2, label=lab)
    ax[1].fill_between(xg[mb], lo[mb] / xg[mb] ** 4, hi[mb] / xg[mb] ** 4, color=col, alpha=0.18, lw=0)
    print(f"{lab}: removed {(y <= a.eps).sum()} of {len(w)}; slope over omega {a.fit[0]}-{a.fit[1]} "
          f"(omega/omega_D {x0:.4f}-{x1:.4f}) = {p[0]:.2f}; omega_0/omega_D = {w0:.4f} (omega_0 = {w0 * wD:.3f})")

# Debye slope indicator: small triangle with slope 3, away from the data
tx0, tx1, ty0 = 0.009, 0.018, 4.0e-4
ty1 = ty0 * (tx1 / tx0) ** 3
ax[0].plot([tx0, tx1, tx1, tx0], [ty0, ty0, ty1, ty0], color="#55554f", lw=1.4)
ax[0].text(tx1 * 1.06, np.sqrt(ty0 * ty1), "3", color="#55554f", fontsize=11, va="center")
ax[0].text(np.sqrt(tx0 * tx1), ty0 * 0.72, "Debye", color="#55554f", fontsize=10, ha="center", va="top")
ax[0].set_xlim(6e-3, 0.4); ax[0].set_ylim(1e-5, 0.2)
ax[0].set_xlabel(r"$\omega/\omega_D$"); ax[0].set_ylabel(r"$F(\omega)$")
ax[0].legend(frameon=False, fontsize=9, loc="upper left")
ax[1].set_xlim(0.03, 0.4); ax[1].set_ylim(5, 50)
ax[1].set_xlabel(r"$\omega/\omega_D$"); ax[1].set_ylabel(r"$F(\omega)\,/\,(\omega/\omega_D)^4$")
ax[1].legend(frameon=False, fontsize=9, loc="upper right")
from matplotlib.ticker import FixedLocator, NullFormatter, FuncFormatter
from matplotlib.ticker import LogLocator, LogFormatterMathtext
ax[1].yaxis.set_major_locator(FixedLocator([5, 10, 20, 50]))
ax[1].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
ax[1].yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
ax[1].yaxis.set_minor_formatter(NullFormatter())
for x_ in ax:
    x_.grid(False)
    x_.set_axisbelow(True)
    for sp in ("top", "right"):
        x_.spines[sp].set_visible(False)
fig.tight_layout()
fig.savefig(a.out, dpi=150)
