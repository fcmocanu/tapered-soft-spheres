#!/usr/bin/env python3
"""Exponent of the non-phononic spectrum with the draft's procedure.

Modes: filtered (PR*N - 1 > eps, default 1, the paper's cut; 2floor = 2x the momentum floor of each N), below the first transverse phonon omega_0 of each
ensemble. Estimator: least-squares slope a of log F_>(omega) against log omega at the mode
frequencies (the cumulative, so the lowest modes carry the weight the draft gives them);
D(omega) ~ omega^beta with beta = a - 1. F_>/omega^4 flat means beta = 3, F_>/omega^5 flat means
beta = 4, so the table also gives the slopes of both (a - 4, a - 5). Errors: bootstrap over IS.
The upper end is varied (f * omega_0, default f = 0.5, 0.4, 0.3): it stays at or below omega_0 / 2, because
F_>/omega^5 bends down from there towards the first transverse phonon (Felix, 13 Oct: fits up to omega_0 were too close
to the phonon). The lower end is the lowest filtered mode (--nskip drops the first few points of the cumulative, where F
is 1/n_modes, 2/n_modes, ...).
The least-squares slope of the cumulative leans on the few softest modes. So the output also gives the local
exponent beta(omega): the maximum-likelihood exponent of D in the window [omega/sqrt 2, omega sqrt 2]
(figlib.local_exponent, 16-84 % bootstrap over parents), and the lowest filtered modes of each ensemble with their PR*N - 1.

Usage: exponent_draft.py results/rho1_N1500_m2.npz results/rho1_N1500_minf.npz [--rho 1.0]
       [--eps 1] [--fracs 0.5 0.4 0.3] [--nskip 0] [--nboot 400] [--out exponent_draft]
Writes OUT.md and OUT.png (F_>/omega^4 and F_>/omega^5 below omega_0 with the first fit of the scan over its window,
and the local exponent).
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figlib as fl  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("npz", nargs="+")
ap.add_argument("--rho", type=float, default=None)
ap.add_argument("--eps", default="1", help="a number, <c>floor = c times the momentum floor of each N, or floor+<d> (figlib.eps_value)")
ap.add_argument("--fracs", type=float, nargs="+", default=[0.5, 0.4, 0.3])
ap.add_argument("--nskip", type=int, default=0)
ap.add_argument("--nboot", type=int, default=400)
ap.add_argument("--out", default="exponent_draft")
a = ap.parse_args()


def slope(e, idx, top, nskip):                   # slope a of the cumulative (beta = a - 1)
    b, _, n = e.draft_exponent(top, e.eps, nskip, nboot=0, idx=np.asarray(idx))
    return b + 1, n


ens = [fl.Ensemble(f, rho=a.rho) for f in a.npz]
for e in ens:
    e.eps = fl.eps_value(a.eps, e.N)
rng = np.random.default_rng(0)
L = [f"# Non-phononic exponent, draft procedure (cumulative F_> below ω₀, ε = {a.eps}, "
     f"bootstrap over parents, {a.nboot} resamples)", "",
     "| ensemble | N | n_IS (parents) | ω₀/ω_D | range (ω/ω_D) | modes | slope a of F_> | β = a − 1 | slope of F_>/ω⁴ | slope of F_>/ω⁵ |",
     "|---|---|---|---|---|---|---|---|---|---|"]
fits = {}
for e in ens:
    for f in a.fracs:
        top = f * e.w0
        s0, n = slope(e, np.arange(e.n), top, a.nskip)
        bs = [slope(e, e.resample(rng), top, a.nskip)[0] for _ in range(a.nboot)]
        ds = float(np.nanstd(bs))
        ws, _ = e._modes(np.arange(e.n), e.eps)
        lo = ws[a.nskip] if len(ws) > a.nskip else np.nan
        fits[(e.label, f)] = s0
        L.append(f"| {fl.plain(e.label)} | {e.N} | {e.n} ({len(e.groups)}) | {e.w0:.3f} | {lo:.3f}–{top:.3f} ({f:g} ω₀) | {n} | "
                 f"{s0:.2f} ± {ds:.2f} | **{s0 - 1:.2f} ± {ds:.2f}** | {s0 - 4:+.2f} | {s0 - 5:+.2f} |")
# local exponent at f * omega_0 (window [x / sqrt 2, x sqrt 2]); NaN where the window holds fewer than 20 modes
LOC = np.array([0.1, 0.12, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7])
loc = {e.label: e.local_exponent(LOC * e.w0, e.eps, nboot=min(a.nboot, 100)) for e in ens}
L += ["", "## Local exponent: maximum likelihood for D(ω) ∝ ω^β in [ω/√2, ω√2] (16–84 % bootstrap over parents)", "",
      "| ω/ω₀ | " + " | ".join(fl.plain(e.label) for e in ens) + " |", "|---|" + "---|" * len(ens)]
for k, f in enumerate(LOC):
    L.append(f"| {f:g} | " + " | ".join(
        "–" if np.isnan(loc[e.label][0][k]) else
        f"{loc[e.label][0][k]:.2f} ({loc[e.label][1][k]:.2f}–{loc[e.label][2][k]:.2f})" for e in ens) + " |")
L += ["", "## Lowest filtered modes (ω/ω_D, PR·N − 1, minimum)", ""]
for e in ens:
    d = fl.load_minima(e.path)
    files = d["files"] if "files" in d.files else [f"IS {k}" for k in range(e.n)]
    w, y, i = (np.concatenate(v) for v in zip(*[(e.W[k], e.Y[k], np.full(len(e.W[k]), k)) for k in range(e.n)]))
    o = np.argsort(np.where(y > e.eps, w, np.inf))[:8]
    L.append(f"- {fl.plain(e.label)}: " + "; ".join(
        f"{w[k] * e.unit / e.wD:.4f}, {y[k]:.1f}, {'/'.join(str(files[i[k]]).split('/')[-2:])}" for k in o))
open(a.out + ".md", "w").write("\n".join(L) + "\n")
print("\n".join(L))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fl.style()
fig, ax = plt.subplots(3, 1, figsize=(5.4, 10.2), sharex=True)
for e in ens:
    ws, Fw = e._modes(np.arange(e.n), e.eps)
    s = ws < e.w0
    for k, n in enumerate((4, 5)):
        ax[k].loglog(ws[s], Fw[s] / ws[s] ** n, color=e.color, lw=1.8, label=e.label, drawstyle="steps-post")
        s0 = fits[(e.label, a.fracs[0])]                         # the scan's first fit, drawn over its window
        t = (ws < a.fracs[0] * e.w0) & (np.arange(len(ws)) >= a.nskip)
        c = np.polyfit(np.log(ws[t]), np.log(Fw[t]), 1)[1]
        xx = np.array([ws[t][0], ws[t][-1]])
        ax[k].loglog(xx, np.exp(c) * xx ** (s0 - n), color=fl.INK, lw=1.4, ls=(0, (1.5, 1.5)))
    b, lo, hi = loc[e.label]
    ok = ~np.isnan(b)
    ax[2].semilogx(LOC[ok] * e.w0, b[ok], "o-", color=e.color, ms=3, lw=1.4)
    ax[2].fill_between(LOC[ok] * e.w0, lo[ok], hi[ok], color=e.color, alpha=0.2, lw=0)
for k, n in enumerate((4, 5)):
    ax[k].set_ylabel(rf"$\mathcal{{F}}_>(\omega)/(\omega/\omega_D)^{n}$")
for k in range(3):
    for e in ens:
        ax[k].axvline(e.w0, color=fl.GREY, lw=1.2, ls=(0, (1, 2)))
for b in (3, 4):
    ax[2].axhline(b, color=fl.GREY, lw=0.8, ls="--")
ax[2].set_ylabel(r"local $\beta$ ($D \propto \omega^\beta$)")
ax[2].set_xlabel(r"$\omega/\omega_D$")
ax[0].legend(frameon=False, fontsize=9)
fl.clean(ax)
fig.tight_layout()
fig.savefig(a.out + ".png", dpi=150)
