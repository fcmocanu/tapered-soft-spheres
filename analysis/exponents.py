#!/usr/bin/env python3
"""Exponent of the non-phononic density of states, D(omega) ~ omega^beta, below the first phonon.

Three estimators, all on the filtered modes (PR*N - 1 > eps), frequencies in omega/omega_D, errors
by bootstrap over IS:
  mle   maximum likelihood for a power law truncated to the window [a, b]:
        p(w) = (beta + 1) w^beta / (b^(beta+1) - a^(beta+1)); uses every mode once, no binning,
        no correlated points (the recommended estimator)
  cum   least-squares slope of log F_>(w) at the mode frequencies, minus 1 (the draft's method;
        neighbouring points are correlated, so its bootstrap error is the honest one)
  loc   local exponent: the MLE in a sliding window of width x2, printed on a grid
Windows: every [a, b] from --windows, reported with the number of modes and b/omega_0, so that
windows reaching the first phonon band (b > ~0.8 omega_0) can be discarded. --eps-scan repeats the
MLE for several filter thresholds.

Usage
  exponents.py results/rho1_N1500_m2.npz results/rho1_N1500_minf.npz [--rho 1.0]
      [--windows 0.03:0.06 0.04:0.08 0.03:0.10 0.05:0.10] [--eps 1] [--eps-scan 0.002 0.3 1 3]
      [--out exponents]        -> exponents.md (tables) and exponents.png (local exponent, MLE vs window)
"""
import argparse
import os
import sys

import numpy as np
from scipy.optimize import minimize_scalar

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figlib as fl  # noqa: E402


def mle(w, a, b):
    w = w[(w > a) & (w < b)]
    n = len(w)
    if n < 5:
        return np.nan, n
    sl = np.log(w).sum()

    def nll(beta):
        c = beta + 1
        return -(n * np.log(c) + beta * sl - n * np.log(b ** c - a ** c))
    r = minimize_scalar(nll, bounds=(-0.9, 20), method="bounded")
    return r.x, n


def boot(e, fn, nb, seed=0):
    rng = np.random.default_rng(seed)
    v = [fn(e.resample(rng)) for _ in range(nb)]
    return float(np.nanstd(v))


def filtered(e, idx, eps):
    return np.concatenate([e.W[i][e.Y[i] > eps] for i in idx])


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("npz", nargs="+")
ap.add_argument("--rho", type=float, default=None)
ap.add_argument("--eps", type=float, default=1.0)
ap.add_argument("--windows", nargs="+", default=["0.03:0.06", "0.04:0.08", "0.05:0.10", "0.03:0.10", "0.04:0.12"])
ap.add_argument("--eps-scan", type=float, nargs="*", default=[0.002, 0.3, 1.0, 3.0])
ap.add_argument("--nboot", type=int, default=300)
ap.add_argument("--out", default="exponents")
a = ap.parse_args()

ens = [fl.Ensemble(f, rho=a.rho) for f in a.npz]
win = [tuple(map(float, w.split(":"))) for w in a.windows]
lines = [f"# Exponent of D(omega) below the first phonon (eps = {a.eps:g}, omega/omega_D, "
         f"bootstrap over IS, {a.nboot} resamples)", ""]
hdr = "| ensemble | N | n_IS | ω₀/ω_D | window | b/ω₀ | modes | β (MLE) | β (cumulative fit − 1) |"
lines += [hdr, "|---|---|---|---|---|---|---|---|---|"]
res = {}
for e in ens:
    lab = fl.plain(e.label)
    for (x0, x1) in win:
        allidx = np.arange(e.n)
        b_mle, nm = mle(filtered(e, allidx, a.eps), x0, x1)
        e_mle = boot(e, lambda k: mle(filtered(e, k, a.eps), x0, x1)[0], a.nboot)
        c, dc = e.fit(x0, x1, a.eps, nboot=a.nboot)
        res[(lab, x0, x1)] = (b_mle, e_mle)
        lines.append(f"| {lab} | {e.N} | {e.n} | {e.w0:.3f} | {x0:g}–{x1:g} | {x1 / e.w0:.2f} | {nm} | "
                     f"{b_mle:.2f} ± {e_mle:.2f} | {c - 1:.2f} ± {dc:.2f} |")
if a.eps_scan:
    lines += ["", f"## Filter sensitivity (MLE, window {win[0][0]:g}–{win[0][1]:g} and {win[-2][0]:g}–{win[-2][1]:g})", "",
              "| ensemble | ε | modes removed / IS | β, " + f"{win[0][0]:g}–{win[0][1]:g}" + " | β, " +
              f"{win[-2][0]:g}–{win[-2][1]:g} |", "|---|---|---|---|---|"]
    for e in ens:
        for eps in a.eps_scan:
            row = []
            for (x0, x1) in (win[0], win[-2]):
                bb, _ = mle(filtered(e, np.arange(e.n), eps), x0, x1)
                eb = boot(e, lambda k: mle(filtered(e, k, eps), x0, x1)[0], min(a.nboot, 150))
                row.append(f"{bb:.2f} ± {eb:.2f}")
            lines.append(f"| {fl.plain(e.label)} | {eps:g} | {e.n_lt(eps) / e.n:.2f} | {row[0]} | {row[1]} |")

xc = np.logspace(np.log10(0.025), np.log10(0.2), 18)
lines += ["", "## Local exponent of D (MLE in a sliding window ×2; [16, 84] % bootstrap)", "",
          "| ω/ω_D | " + " | ".join(fl.plain(e.label) for e in ens) + " |", "|---|" + "---|" * len(ens)]
locs = [e.local_exponent(xc, a.eps, nboot=150) for e in ens]
for k, x in enumerate(xc):
    lines.append(f"| {x:.3f} | " + " | ".join(
        (f"{l[0][k]:.2f} [{l[1][k]:.2f}, {l[2][k]:.2f}]" if np.isfinite(l[0][k]) else "–") for l in locs) + " |")
open(a.out + ".md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fl.style()
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2))
for e, l in zip(ens, locs):
    ok = np.isfinite(l[0])
    ax[0].semilogx(xc[ok], l[0][ok], color=e.color, lw=2.2, label=e.label)
    b = ok & np.isfinite(l[1])
    ax[0].fill_between(xc[b], l[1][b], l[2][b], color=e.color, alpha=0.15, lw=0)
    ax[0].axvline(e.w0, color=e.color, lw=1.2, ls=(0, (1, 2)))
    lab = fl.plain(e.label)
    xs = np.arange(len(win))
    off = (ens.index(e) - (len(ens) - 1) / 2) * 0.12
    ax[1].errorbar(xs + off, [res[(lab,) + w][0] for w in win], yerr=[res[(lab,) + w][1] for w in win],
                   fmt="o", color=e.color, ms=6, capsize=2, label=e.label)
for v in (3, 4):
    for x_ in ax:
        x_.axhline(v, color=fl.GREY, lw=1.0, ls=(0, (1, 2)))
ax[0].set_xlabel(r"$\omega/\omega_D$"); ax[0].set_ylabel(r"local exponent of $D(\omega)$")
ax[1].set_xticks(range(len(win))); ax[1].set_xticklabels([f"{x0:g}–{x1:g}" for x0, x1 in win], rotation=20)
ax[1].set_xlabel(r"window in $\omega/\omega_D$"); ax[1].set_ylabel(r"$\beta$ (MLE), $D \sim \omega^\beta$")
ax[0].legend(frameon=False, fontsize=9)
fl.clean(ax)
fig.tight_layout()
fig.savefig(a.out + ".png", dpi=150)
