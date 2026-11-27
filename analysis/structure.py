#!/usr/bin/env python3
"""Figure 3: radial distribution function g(r) and static structure factor S(q) from
equilibrium snapshots (the swap-sampled parents of the IS ensembles, traj*_snap*.data).

S(q) = < |sum_j exp(i q.r_j)|^2 > / N on the reciprocal lattice of the box, averaged over
shells of width dq (at most --nq vectors per shell, chosen at random) and over snapshots.
g(r) is the total (number-number) pair distribution up to L/2.

Usage
  structure.py OUT model:'runs/rho1.0/N1500/m2/t*/traj*_snap*.data' [model:GLOB ...]
               [--rmax 5] [--qmax 20] [--dq 0.1] [--nq 150] [--every 1]
Writes OUT.npz (per model: r, g, q, S) and OUT.png (two panels, figlib style); prints the
S(q) first-peak position (the q to use for F_s).
"""
import argparse
import glob
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
try:                                   # as a package module: from analysis.structure import structure
    from . import figlib as fl
    from tools.hessian import read_config
except ImportError:
    sys.path.insert(0, HERE)
    sys.path.insert(0, os.path.join(HERE, "..", "tools"))
    import figlib as fl  # noqa: E402
    from hessian import read_config  # noqa: E402


def qvectors(L, qmax, dq, nq, rng):
    n = int(np.ceil(qmax * L / (2 * np.pi)))
    g = np.arange(-n, n + 1)
    Q = np.array(np.meshgrid(g, g, g, indexing="ij")).reshape(3, -1).T * (2 * np.pi / L)
    q = np.linalg.norm(Q, axis=1)
    keep = (q > 0) & (q <= qmax)
    Q, q = Q[keep], q[keep]
    # one of each +-q pair (S(q) = S(-q))
    first = (Q[:, 0] > 0) | ((Q[:, 0] == 0) & (Q[:, 1] > 0)) | ((Q[:, 0] == 0) & (Q[:, 1] == 0) & (Q[:, 2] > 0))
    Q, q = Q[first], q[first]
    shell = np.floor(q / dq).astype(int)
    sel = []
    for s in np.unique(shell):
        idx = np.nonzero(shell == s)[0]
        sel.append(idx if len(idx) <= nq else rng.choice(idx, nq, replace=False))
    sel = np.concatenate(sel)
    return Q[sel], shell[sel]


def analyse(files, rmax, qmax, dq, nq):
    rng = np.random.default_rng(0)
    edges = np.linspace(0, rmax, int(rmax / 0.01) + 1)
    H = np.zeros(len(edges) - 1)
    Ssum = None
    npair_norm = 0.0
    for fn in files:
        x, _, L = read_config(fn)
        N = len(x)
        if Ssum is None:
            Q, sh = qvectors(L, qmax, dq, nq, rng)
            ush, inv = np.unique(sh, return_inverse=True)
            Ssum = np.zeros(len(ush)); cnt = np.bincount(inv)
        rm = min(rmax, L / 2)
        pr = cKDTree(x, boxsize=L).query_pairs(rm, output_type="ndarray")
        d = x[pr[:, 0]] - x[pr[:, 1]]; d -= L * np.round(d / L)
        H += np.histogram(np.linalg.norm(d, axis=1), edges)[0]
        npair_norm += N * (N - 1) / 2 / L ** 3
        S = np.zeros(len(Q))
        for k in range(0, len(Q), 2000):                   # blocks keep memory small
            ph = x @ Q[k:k + 2000].T
            S[k:k + 2000] = (np.cos(ph).sum(0) ** 2 + np.sin(ph).sum(0) ** 2) / N
        Ssum += np.bincount(inv, weights=S)
    r = 0.5 * (edges[1:] + edges[:-1])
    shell_vol = 4 / 3 * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    g = H / (npair_norm * shell_vol)
    q = (ush + 0.5) * dq
    return r, g, q, Ssum / (cnt * len(files))


def gx(files, xc=1.25, nonadd=0.2, xmax=4.5, dx=0.01):
    """Pair-scaled radial distribution g(x), x = r_ij / r_c,ij with r_c,ij = xc * sigma_ij and
    sigma_ij = (sigma_i + sigma_j)/2 * (1 - nonadd |sigma_i - sigma_j|) (the pair styles' rule): the draft's Fig. 3
    lower panel. Normalised by the ideal-gas count, which for bin x sums 4 pi x^2 dx r_c,ij^3 / V over the pairs
    whose distance r_c,ij * x is still below L/2 (so every x up to xmax is normalised correctly although large pairs
    cannot be followed as far as small ones). Returns (x, g)."""
    if isinstance(files, str):
        files = sorted(glob.glob(files))
    edges = np.arange(0.0, xmax + dx / 2, dx)
    H = np.zeros(len(edges) - 1); E = np.zeros(len(edges) - 1)
    for fn in files:
        x, q, L = read_config(fn)
        N = len(x)
        iu = np.triu_indices(N, 1)
        rc_all = xc * 0.5 * (q[iu[0]] + q[iu[1]]) * (1 - nonadd * np.abs(q[iu[0]] - q[iu[1]]))
        order = np.sort(rc_all); c3 = np.concatenate([[0.0], np.cumsum(order ** 3)])
        pr = cKDTree(x, boxsize=L).query_pairs(L / 2, output_type="ndarray")
        d = x[pr[:, 0]] - x[pr[:, 1]]; d -= L * np.round(d / L)
        qi, qj = q[pr[:, 0]], q[pr[:, 1]]
        rc = xc * 0.5 * (qi + qj) * (1 - nonadd * np.abs(qi - qj))
        xs = np.linalg.norm(d, axis=1) / rc
        H += np.histogram(xs[xs * rc < L / 2], edges)[0]
        # pairs that can reach bin k entirely inside L/2: r_c <= (L/2) / edges[k+1]
        lim = (L / 2) / edges[1:]
        E += 4 / 3 * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3) / L ** 3 * c3[np.searchsorted(order, lim, "right")]
        # (pairs cut inside a bin are dropped from both the count and the norm by the same rule, up to dx)
    xm = 0.5 * (edges[1:] + edges[:-1])
    with np.errstate(invalid="ignore", divide="ignore"):
        return xm, np.where(E > 0, H / E, np.nan)


def structure(files, rmax=5.0, qmax=20.0, dq=0.1, nq=150, every=1):
    """g(r) and S(q) averaged over the snapshot files (a list, or a glob pattern).
    Returns dict(r, g, q, S, n) and the first-peak positions r_peak, q_peak."""
    if isinstance(files, str):
        files = sorted(glob.glob(files))
    files = list(files)[::every]
    if not files:
        raise FileNotFoundError("no snapshot files")
    r, g, q, S = analyse(files, rmax, qmax, dq, nq)
    ok = q > 3
    return dict(r=r, g=g, q=q, S=S, n=len(files), r_peak=r[np.argmax(g)],
                q_peak=q[np.argmax(np.where(ok, S, -1))])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("specs", nargs="+")
    ap.add_argument("--rmax", type=float, default=5.0)
    ap.add_argument("--qmax", type=float, default=20.0)
    ap.add_argument("--dq", type=float, default=0.1)
    ap.add_argument("--nq", type=int, default=150)
    ap.add_argument("--every", type=int, default=1, help="use every k-th snapshot")
    a = ap.parse_args()

    fl.style()
    res = {}
    for spec in a.specs:
        m, pat = spec.split(":", 1)
        files = sorted(glob.glob(pat))[::a.every]
        if not files:
            sys.exit(f"no files match {pat}")
        r, g, q, S = analyse(files, a.rmax, a.qmax, a.dq, a.nq)
        res[m] = dict(r=r, g=g, q=q, S=S, n=len(files))
        k1 = np.argmax(g); ok = q > 3; kq = np.argmax(np.where(ok, S, -1))
        print(f"{m}: {len(files)} snapshots; g(r) first peak r = {r[k1]:.3f} (g = {g[k1]:.2f}); "
              f"S(q) first peak q = {q[kq]:.2f} (S = {S[kq]:.2f})")
    np.savez(a.out + ".npz", **{f"{m}_{k}": v for m, d in res.items() for k, v in d.items()})

    fig, ax = fl.panels(2, sharex=False)                            # paper Fig. 3: S(q) over g(r)
    for m, d in res.items():
        kw = dict(color=fl.COLORS.get(m, fl.INK), lw=1.8, label=fl.LABELS.get(m, m))
        ax[0].plot(d["q"], d["S"], **kw)
        ax[1].plot(d["r"], d["g"], **kw)
    ax[0].set_xlabel(r"$q$"); ax[0].set_ylabel(r"$S(q)$"); ax[0].set_xlim(0, a.qmax)
    ax[0].axhline(1, color=fl.GREY, lw=0.8, ls=(0, (1, 2)))
    ax[1].set_xlabel(r"$r$"); ax[1].set_ylabel(r"$g(r)$"); ax[1].set_xlim(0.5, a.rmax)
    for k, x_ in enumerate(ax):
        fl.letter(x_, k)
    ax[0].legend(frameon=False, fontsize=9)
    fl.clean(ax)
    fig.tight_layout()
    fig.savefig(a.out + ".png", dpi=150)
