#!/usr/bin/env python3
"""Compare minima reached by two minimisers from the same starting configurations (the paired Fig. 8 re-run):
the displacement field between the two minima, and where the rattler-like particles sit.

For every IS file present in both directories (same name = same parent, same velocities and thermostat seed, same 100 MD steps):
  - dE/N, and the displacement field u_i = r_i(B) - r_i(A) (minimum image, mean removed): max |u_i|, the
    displacement participation N_u = (sum |u|^2)^2 / sum |u|^4 (1 = one particle moved, N = all moved equally),
    and the number of particles moved by more than --umin;
    class: "same" (max |u| < --same), "local" (N_u <= --local particles), "collective" (otherwise);
  - the lowest --k non-zero modes of each minimum (shift-invert, with eigenvectors): rattler-like modes
    (PR*N - 1 <= --eps) with their frequency and the particle carrying them (largest weight);
  - for each rattler particle: its closest neighbour in pair-scaled units, x_min = min_j r_ij / r_c,ij, its number
    of neighbours inside the cutoff, and its local stiffness (smallest eigenvalue of its 3x3 Hessian block),
    in both minima.
Hypothesis under test (ideas log E3): CG/HFTN leave rattlers deeper in the flat part of the taper than FIRE/SD,
i.e. at larger x_min, lower local stiffness and lower frequency, while the rest of the configuration is the same.

Usage
  pair_minima.py OUT runs/preprint/N1500/minimisers/fire runs/preprint/N1500/minimisers/cg [--model minf]
Prints a summary and writes OUT.npz (per pair), OUT.png (omega of the rattler-like modes vs x_min, both
minimisers; displacement classes) and OUT_fields.png: displacement fields u = r(B) - r(A) of a few pairs, as in
Nishikawa, Ozawa, Ikeda, Chaudhuri & Berthier, PRX 12, 021001 (2022), Fig. 5 (CG minus FIRE from the same start),
here in 3D: a slab through the most displaced particle with magnified in-plane arrows, and |u_i| against the distance
from that particle with an r^-2 guide. A rattler that only moved within its cage shows one arrow and no far field; a
local rearrangement shows an Eshelby-like quadrupolar pattern with a ~ r^-2 tail.
"""
import argparse
import glob
import os
import sys

import numpy as np
import scipy.sparse.linalg as spla
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
from hessian import read_config, pairs, hessian  # noqa: E402
from potential import XCUT  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("out")
ap.add_argument("dirA")
ap.add_argument("dirB")
ap.add_argument("--model", default="minf")
ap.add_argument("--k", type=int, default=12, help="lowest modes computed per minimum")
ap.add_argument("--eps", type=float, default=2e-3, help="rattler-like: PR*N - 1 <= eps")
ap.add_argument("--same", type=float, default=1e-6)
ap.add_argument("--local", type=float, default=3.0)
ap.add_argument("--umin", type=float, default=1e-3)
ap.add_argument("--max", type=int, default=0, help="only the first MAX pairs (0 = all)")
ap.add_argument("--fields", type=int, default=3,
                help="draw the displacement field of this many example pairs (Nishikawa et al., PRX 12, 021001, Fig. 5 "
                     "in 3D): a slab through the most displaced particle with in-plane arrows, and |u| vs distance")
ap.add_argument("--show", nargs="*", default=None, help="IS file names to draw (instead of automatic examples)")
ap.add_argument("--slab", type=float, default=1.0, help="half thickness of the slab drawn (length units)")
a = ap.parse_args()
nameA, nameB = os.path.basename(a.dirA.rstrip("/")), os.path.basename(a.dirB.rstrip("/"))


def analyse(fn):
    x, q, L = read_config(fn)
    P = pairs(x, q, L, a.model)
    H = hessian(P)
    N = P["N"]
    lam, vec = spla.eigsh(H, k=a.k + 3, sigma=-1e-4, which="LM")
    o = np.argsort(lam); lam, vec = lam[o], vec[:, o]
    keep = lam > 1e-10                                         # drop translations / numerical zeros
    lam, vec = lam[keep], vec[:, keep]
    w2 = (vec.reshape(N, 3, -1) ** 2).sum(1)
    pr = w2.sum(0) ** 2 / (N * (w2 ** 2).sum(0))
    part = w2.argmax(0)
    xs = P["r"] / (XCUT * P["s"])
    xmin = np.full(N, np.inf); np.minimum.at(xmin, P["i"], xs); np.minimum.at(xmin, P["j"], xs)
    nb = np.bincount(P["i"], minlength=N) + np.bincount(P["j"], minlength=N)
    return dict(x=x, L=L, E=P["V"].sum() / N, N=N, H=H, lam=lam, pr=pr, part=part, xmin=xmin, nb=nb)


def self_stiffness(H, p):
    B = H[3 * p:3 * p + 3, 3 * p:3 * p + 3].toarray()
    return np.linalg.eigvalsh(B)[0]


files = sorted(set(os.path.basename(f) for f in glob.glob(os.path.join(a.dirA, "IS_*.dump")))
               & set(os.path.basename(f) for f in glob.glob(os.path.join(a.dirB, "IS_*.dump"))))
if a.max:
    files = files[:a.max]
if not files:
    sys.exit("no common IS files")
rows, ratt, fields = [], [], {}                        # ratt: (which, omega, particle, xmin_A, xmin_B, k_A, k_B, nb_A, nb_B, |u_p|)
for f in files:
    A, B = analyse(os.path.join(a.dirA, f)), analyse(os.path.join(a.dirB, f))
    u = B["x"] - A["x"]; u -= A["L"] * np.round(u / A["L"]); u -= u.mean(0)
    un = np.linalg.norm(u, axis=1)
    Nu = (un ** 2).sum() ** 2 / max((un ** 4).sum(), 1e-300)
    cls = "same" if un.max() < a.same else ("local" if Nu <= a.local else "collective")
    rows.append((f, B["E"] - A["E"], un.max(), Nu, int((un > a.umin).sum()), cls))
    fields[f] = (A["x"], u, A["L"])
    for tag, S in (("A", A), ("B", B)):
        for l, p_r, p in zip(S["lam"], S["pr"], S["part"]):
            if p_r * S["N"] - 1 <= a.eps:
                ratt.append((tag, np.sqrt(l), p, A["xmin"][p], B["xmin"][p], self_stiffness(A["H"], p),
                             self_stiffness(B["H"], p), A["nb"][p], B["nb"][p], un[p], f))

cl = np.array([r[5] for r in rows])
print(f"{len(rows)} paired minima, {nameA} (A) vs {nameB} (B)")
for c in ("same", "local", "collective"):
    sel = cl == c
    if sel.any():
        dE = np.array([r[1] for r in rows])[sel]
        print(f"  {c:10s} {sel.sum():4d}  dE/N (B - A): median {np.median(dE):+.2e}, range {dE.min():+.2e} .. {dE.max():+.2e}")
print(f"  (same: max|u| < {a.same:g}; local: displacement participation <= {a.local:g} particles)")
if ratt:
    R = np.array([r[1:10] for r in ratt], float); tag = np.array([r[0] for r in ratt])
    print(f"\nrattler-like modes among the lowest {a.k} (PR*N - 1 <= {a.eps:g}): {nameA} {int((tag == 'A').sum())}, "
          f"{nameB} {int((tag == 'B').sum())}")
    for t, nm in (("A", nameA), ("B", nameB)):
        s = tag == t
        if s.any():
            xm = R[s, 2] if t == "A" else R[s, 3]
            print(f"  {nm:6s}: omega median {np.median(R[s, 0]):.2e} (min {R[s, 0].min():.2e}); particle x_min median "
                  f"{np.median(xm):.4f}; local stiffness median {np.median(R[s, 4] if t == 'A' else R[s, 5]):.2e}")
    print("\nsame particle in both minima (rattler-like in at least one): x_min A -> B, local stiffness A -> B, |u_p|")
    seen = set()
    for r in ratt:
        key = (r[10], r[2])
        if key in seen:
            continue
        seen.add(key)
        print(f"  {r[10]:24s} p={r[2]:5d} [{'rattler in ' + (nameA if r[0] == 'A' else nameB):>18s}, omega {r[1]:.2e}]  "
              f"x_min {r[3]:.4f} -> {r[4]:.4f}   k {r[5]:.2e} -> {r[6]:.2e}   neighbours {int(r[7])} -> {int(r[8])}   "
              f"|u| {r[9]:.2e}")
np.savez(f"{a.out}.npz", files=np.array([r[0] for r in rows]), dE=np.array([r[1] for r in rows]),
         umax=np.array([r[2] for r in rows]), Nu=np.array([r[3] for r in rows]),
         nmoved=np.array([r[4] for r in rows]), cls=cl,
         ratt=np.array([r[1:10] for r in ratt], float) if ratt else np.zeros((0, 9)),
         ratt_tag=np.array([r[0] for r in ratt]), ratt_file=np.array([r[10] for r in ratt]))
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
if ratt:
    for t, nm, c in (("A", nameA, "#fc8d62"), ("B", nameB, "#66c2a5")):
        s = tag == t
        ax[0].loglog(1 - (R[s, 2] if t == "A" else R[s, 3]), R[s, 0], "o", ms=4, color=c, label=nm)
    ax[0].set_xlabel(r"$1 - x_{\min}$ of the rattler particle"); ax[0].set_ylabel(r"$\omega$ of the rattler-like mode")
    ax[0].legend(frameon=False)
Nu = np.array([r[3] for r in rows])
ax[1].hist(np.log10(np.maximum(Nu, 1)), bins=30, color="grey")
ax[1].set_xlabel(r"$\log_{10} N_u$ (particles displaced between the two minima)"); ax[1].set_ylabel("pairs")
fig.tight_layout(); fig.savefig(f"{a.out}.png", dpi=200)


def draw_field(axq, axr, x, u, L, title):
    """Slab through the most displaced particle: in-plane arrows (magnified); |u| vs distance from that particle."""
    un = np.linalg.norm(u, axis=1)
    c = x[un.argmax()]
    d = x - c; d -= L * np.round(d / L)
    r = np.linalg.norm(d, axis=1)
    sl = np.abs(d[:, 2]) < a.slab
    mag = 0.6 / max(np.percentile(un[sl], 99.5), 1e-12)           # the largest arrows ~ 0.6 particle diameters
    axq.scatter(d[sl, 0], d[sl, 1], s=4, color="0.75", lw=0)
    axq.quiver(d[sl, 0], d[sl, 1], mag * u[sl, 0], mag * u[sl, 1], angles="xy", scale_units="xy", scale=1,
               width=0.004, color="black")
    axq.set_xlim(-L / 2, L / 2); axq.set_ylim(-L / 2, L / 2); axq.set_aspect("equal")
    axq.set_xticks([]); axq.set_yticks([])
    axq.set_title(f"{title}\narrows x{mag:.3g}, slab |z| < {a.slab:g}", fontsize=8)
    o = np.argsort(r)[1:]
    axr.loglog(r[o], un[o], ".", ms=2, color="0.3")
    rr = np.array([0.8, L / 2])
    ref = np.median(un[o][(r[o] > 1.5) & (r[o] < 2.5)]) if ((r[o] > 1.5) & (r[o] < 2.5)).any() else un[o][0]
    axr.loglog(rr, ref * (rr / 2.0) ** -2, "--", color="C3", lw=1, label=r"$r^{-2}$")
    axr.set_xlabel(r"distance from the most displaced particle"); axr.set_ylabel(r"$|u_i|$")
    axr.legend(frameon=False, fontsize=8)


moved = [r for r in rows if r[5] != "same"]
if a.show:
    pick = [r for r in rows if r[0] in set(a.show)]
elif moved and a.fields > 0:
    moved.sort(key=lambda r: r[3])                                # by displacement participation N_u
    idx = np.unique(np.linspace(0, len(moved) - 1, min(a.fields, len(moved))).round().astype(int))
    pick = [moved[i] for i in idx]                               # from the most local to the most collective
else:
    pick = []
if pick:
    fig, ax = plt.subplots(2, len(pick), figsize=(3.4 * len(pick), 6.4), squeeze=False)
    for j, r in enumerate(pick):
        x, u, L = fields[r[0]]
        draw_field(ax[0, j], ax[1, j], x, u, L,
                   f"{r[0].replace('IS_', '').replace('.dump', '')}: {nameB} - {nameA}\n"
                   f"N_u = {r[3]:.1f}, max|u| = {r[2]:.2g}, dE/N = {r[1]:+.1e}")
    fig.tight_layout(); fig.savefig(f"{a.out}_fields.png", dpi=200)
    print(f"displacement fields of {len(pick)} pairs (by N_u, local -> collective): {a.out}_fields.png")
print(f"\nwrote {a.out}.npz, {a.out}.png")
