#!/usr/bin/env python3
"""Figures from is_summary.py npz files.
Panels: g(x) | PR*N-1 vs omega (ultralocal = w1 >= W1CUT marked) | total F(omega)
| F>(omega) with the PR filter PR*N-1 > eps(N) | F>(omega) with the
single-particle-weight filter (w1 < W1CUT).
eps(N) = f(N) * c, with f(N) the exact floor of PR*N-1 (a mode on one particle,
orthogonal to the rigid translations): f = N^2/((N-1)^2 (1+(N-1)^-3)) - 1
= 2/N + 3/N^2 + ... ; c = 1.5 by default (see docs/pr_threshold.md).
c = 1 removes nothing: f is a lower bound that every mode satisfies.  The zero eigenspace (translations
+ floppy modes) is already removed by tools/hessian.modes.
F is normalised by the number of non-zero modes, F = N[omega_a < omega] / N_total.
Usage: plot_summary.py OUT.png model:file.npz ... [--c 1.5 | --eps VALUE] [--w1cut 0.99]"""
import argparse, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("specs", nargs="+")
ap.add_argument("--eps", type=float, default=None); ap.add_argument("--c", type=float, default=1.5); ap.add_argument("--w1cut", type=float, default=0.99)
a = ap.parse_args()
cols = {"poly": "#2a9d8f", "m2": "#e76f51", "minf": "#577590"}
edges = np.linspace(0.4, 1.0, 121); ctr = 0.5 * (edges[1:] + edges[:-1]); dx = edges[1] - edges[0]
fig, ax = plt.subplots(1, 5, figsize=(21, 3.8))
for spec in a.specs:
    m, fn = spec.split(":"); d = np.load(fn, allow_pickle=True); N = int(d["N"])
    c = cols.get(m)
    h = d["X"].sum(0).astype(float); ax[0].plot(ctr, h / (h.sum() * dx), c=c, label=m)
    w = np.concatenate(list(d["W"])); pr = np.concatenate(list(d["PR"])); w1 = np.concatenate(list(d["W1"]))
    y = pr * N - 1; ul = w1 >= a.w1cut
    floorN = N**2 / ((N - 1)**2 * (1 + (N - 1)**-3.0)) - 1
    eps = a.eps if a.eps is not None else a.c * floorN
    ax[1].loglog(w[~ul], np.maximum(y[~ul], 1e-5), ".", ms=2, alpha=0.35, c=c, label=f"{m}")
    ax[1].loglog(w[ul], np.maximum(y[ul], 1e-5), "x", ms=4, c=c, label=f"{m}: w1 ≥ {a.w1cut}")
    tot = len(w)
    for k, sel in ((2, np.ones_like(w, bool)), (3, y > eps), (4, ~ul)):
        ws = np.sort(w[sel]); ax[k].loglog(ws, np.arange(1, len(ws) + 1) / tot, c=c, label=f"{m} ({(~sel).sum()} removed)")
    print(f"{m}: modes {tot}, zero modes removed per IS {dict(zip(*np.unique(d['NZ'], return_counts=True)))}, "
          f"PR filter removes {(y <= eps).sum()}, w1 filter removes {ul.sum()}, "
          f"w1-ultralocal passing PR filter {(ul & (y > eps)).sum()}")
ax[0].set_xlabel("x = r / r_c"); ax[0].set_ylabel("pair density in x"); ax[0].legend()
ax[1].axhline(eps, ls="--", c="k", lw=0.8); ax[1].set_xlabel("ω"); ax[1].set_ylabel("PR·N − 1"); ax[1].legend(fontsize=7)
ax[2].set_title("total F(ω)"); ax[3].set_title(f"PR filter: PR·N−1 > {eps:.2e}" + ("" if a.eps is not None else f" (= {a.c:g}·floor(N))")); ax[4].set_title(f"weight filter: w1 < {a.w1cut}")
for k in (2, 3, 4):
    ax[k].set_xlabel("ω"); ax[k].set_ylabel("F(ω)"); ax[k].set_xlim(3e-3, 3); ax[k].set_ylim(1e-6, 1.5); ax[k].legend(fontsize=7)
fig.tight_layout(); fig.savefig(a.out, dpi=130)
