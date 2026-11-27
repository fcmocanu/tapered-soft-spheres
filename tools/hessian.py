#!/usr/bin/env python3
"""Analytic sparse Hessian, low-frequency modes and athermal elastic moduli of
inherent structures of the polydisperse tapered-IPL model.

H^{ab}_{ij} = -K^{ab}_{ij} (i != j),  H_ii = sum_j K_ij,
K_ij = [V'' - V'/r] n n^T + (V'/r) I            (masses = 1)

Modes:
  dense  : all 3N eigenpairs with LAPACK (N up to a few thousand)
  partial: the lowest max(k, frac*3N) eigenpairs with LAPACK dsyevr on the dense matrix
           (memory ~ 8 (3N)^2 bytes + vectors: ~12 GB at N = 12000, where a full
           diagonalisation with vectors does not fit in 32 GB)
  sparse : k lowest eigenpairs by shift-invert Lanczos (ARPACK), sigma < 0
  gpu    : dense eigh on GPU with CuPy (if installed)

Moduli (T = 0, nonaffine linear response, no diagonalisation needed):
  X(eta) = (1/V) [ sum_pairs (V''-V'/r) r^2 (n.eta.n)^2 + V' r |eta n|^2
                   - Xi^T H^+ Xi ]
  Bulk (dilation eta = I):   K = X(I)/9 + 2p/3
  Shear (simple shear eta = e_a e_b^T, a != b):  G = X(eta)
  Both are the stress-strain (Birch) coefficients, i.e. what an athermal
  quasistatic strain step measures.  For reference the script also reports the
  convention K' = X(I)/9, G' = X(sym. shear) used in glass_taper/moduli.py,
  which differ by pressure terms: K = K' + 2p/3, G = G' - p/2.
"""
import argparse
import sys
import os
import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla
from scipy.spatial import cKDTree

try:                                   # as a package module: from tools.hessian import ...
    from .potential import pair, sigma_ij, XCUT
except ImportError:                    # as a script or with tools/ on sys.path
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from potential import pair, sigma_ij, XCUT  # noqa: E402


# ----------------------------------------------------------------------------- I/O
def read_config(fn):
    """LAMMPS dump (id q x y z ...) or data file (atom_style charge)."""
    txt = open(fn).read()
    if txt.startswith("ITEM:"):
        lines = txt.splitlines()
        N = int(lines[3])
        lo, hi = map(float, lines[5].split()[:2])
        cols = lines[8].split()[2:]
        a = np.array([l.split() for l in lines[9:9 + N]], float)
        ic = {c: k for k, c in enumerate(cols)}
        a = a[np.argsort(a[:, ic["id"]])]
        xk = [c for c in ("x", "xu") if c in ic][0]
        x = a[:, [ic[xk], ic[xk[0].replace("x", "y") + xk[1:]], ic[xk.replace("x", "z")]]]
        q = a[:, ic["q"]]
    else:
        head, body = txt.split("Atoms", 1)
        lo, hi = map(float, [l for l in head.splitlines() if "xlo" in l][0].split()[:2])
        rows = []
        for l in body.splitlines()[1:]:
            s = l.split("#")[0].split()
            if len(s) >= 6:
                rows.append(s[:6])
            elif rows and not s:
                continue
            elif rows:
                break
        a = np.array(rows, float)
        a = a[np.argsort(a[:, 0])]
        q = a[:, 2]
        x = a[:, 3:6]
    L = hi - lo
    return (x - lo) % L, q, L


# ----------------------------------------------------------------------------- pairs
def pairs(x, q, L, model):
    tree = cKDTree(x, boxsize=L)
    pr = tree.query_pairs(XCUT * q.max() * 1.0000001, output_type="ndarray")
    i, j = pr[:, 0], pr[:, 1]
    d = x[i] - x[j]
    d -= L * np.round(d / L)
    r = np.sqrt((d * d).sum(1))
    s = sigma_ij(q[i], q[j])
    keep = r < XCUT * s
    i, j, d, r, s = i[keep], j[keep], d[keep], r[keep], s[keep]
    V, V1, V2 = pair(model, r, s)
    return dict(i=i, j=j, n=d / r[:, None], r=r, s=s, V=V, V1=V1, V2=V2, N=len(q), L=L)


def hessian(P):
    N, i, j, n, r, V1, V2 = P["N"], P["i"], P["j"], P["n"], P["r"], P["V1"], P["V2"]
    a = V2 - V1 / r
    b = V1 / r
    K = a[:, None, None] * n[:, :, None] * n[:, None, :] + b[:, None, None] * np.eye(3)
    rows, cols, vals = [], [], []
    ii = 3 * i[:, None] + np.arange(3)
    jj = 3 * j[:, None] + np.arange(3)
    for (A, B, sign) in ((ii, jj, -1.0), (jj, ii, -1.0), (ii, ii, 1.0), (jj, jj, 1.0)):
        rows.append(np.repeat(A, 3, axis=1).ravel())
        cols.append(np.tile(B, (1, 3)).ravel())
        vals.append(sign * K.ravel())
    H = sps.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                       shape=(3 * N, 3 * N)).tocsr()
    return H


def participation_ratio(vecs, N):
    e2 = (vecs.reshape(N, 3, -1) ** 2).sum(1)
    return (e2.sum(0) ** 2) / (N * (e2 ** 2).sum(0))


def max_particle_weight(vecs, N):
    """w1 = largest single-particle share |e_i|^2 of each (normalised) mode."""
    return (vecs.reshape(N, 3, -1) ** 2).sum(1).max(0)


def modes(H, N, method="sparse", k=200, sigma=-1e-4, zero_tol=1e-8, frac=None, return_neg=False):
    """Eigenmodes above the zero eigenspace.

    The zero eigenspace (|lambda| < zero_tol * lambda_max) is removed as a whole:
    it contains the 3 rigid translations (a periodic box has no rotational zero
    modes) plus any floppy modes of under-coordinated particles.
    Negative eigenvalues below -zero_tol * lambda_max mark a (quasi-)saddle, not a minimum;
    they are never returned as modes, and are counted separately (n_neg) with return_neg=True.
    Returns lam, omega, PR, w1 (max single-particle weight), n_zero [, n_neg, lam_min]."""
    if method == "dense":
        lam, vec = np.linalg.eigh(H.toarray())
        lmax = lam[-1]
    elif method == "partial":
        import scipy.linalg as sla
        m = min(3 * N, max(k, int(np.ceil((frac or 0.1) * 3 * N))))
        lmax = spla.eigsh(H, k=1, which="LA", return_eigenvectors=False)[0]
        lam, vec = sla.eigh(H.toarray(), subset_by_index=[0, m - 1], driver="evr",
                            overwrite_a=True, check_finite=False)
    elif method == "gpu":
        import cupy as cp
        lam, vec = cp.linalg.eigh(cp.asarray(H.toarray()))
        lam, vec = cp.asnumpy(lam), cp.asnumpy(vec)
        lmax = lam[-1]
    else:
        lam, vec = spla.eigsh(H, k=k, sigma=sigma, which="LM")
        o = np.argsort(lam)
        lam, vec = lam[o], vec[:, o]
        lmax = spla.eigsh(H, k=1, which="LA", return_eigenvectors=False)[0]
    keep = lam > zero_tol * lmax
    neg = lam < -zero_tol * lmax
    n_neg, lam_min = int(neg.sum()), float(lam.min())
    nzero = int((~keep & ~neg).sum())
    if nzero < 3:
        raise RuntimeError(f"only {nzero} zero modes found; increase zero_tol or check the minimisation")
    lam, vec = lam[keep], vec[:, keep]
    w = np.sqrt(lam)
    out = (lam, w, participation_ratio(vec, N), max_particle_weight(vec, N), nzero)
    return out + (n_neg, lam_min) if return_neg else out


# ----------------------------------------------------------------------------- moduli
def moduli(P, H, ridge=1e-12):
    N, L = P["N"], P["L"]
    Vol = L ** 3
    i, j, n, r, V1, V2 = P["i"], P["j"], P["n"], P["r"], P["V1"], P["V2"]
    p = np.sum(-V1 * r) / (3 * Vol)
    lu = spla.splu((H + ridge * sps.identity(3 * N)).tocsc())

    def X(eta):
        a = np.einsum("pa,ab,pb->p", n, eta, n)
        en = n @ eta.T                     # (eta n)
        born = np.sum((V2 - V1 / r) * r ** 2 * a ** 2 + V1 * r * (en ** 2).sum(1))
        # Xi_i = d F_i / d gamma  (force on i under affine strain), pair contribution
        c = (a * (V2 * r - V1))[:, None] * n + V1[:, None] * en
        Xi = np.zeros((N, 3))
        np.add.at(Xi, i, c)
        np.add.at(Xi, j, -c)
        Xi = Xi.ravel()
        Xi -= np.tile(Xi.reshape(N, 3).mean(0), N)    # remove net force (translations)
        u = lu.solve(Xi)
        return (born - Xi @ u) / Vol, born / Vol

    XI, XIb = X(np.eye(3))
    K = XI / 9 + 2 * p / 3
    Gs, Gsym = [], []
    for a_, b_ in ((0, 1), (1, 2), (0, 2)):
        e = np.zeros((3, 3)); e[a_, b_] = 1.0
        Gs.append(X(e)[0])
        es = np.zeros((3, 3)); es[a_, b_] = es[b_, a_] = 0.5
        Gsym.append(X(es)[0])
    G = float(np.mean(Gs))
    return dict(K=K, G=G, Gxyz=Gs, p=p, K_born=XIb / 9 + 2 * p / 3,
                K_alt=XI / 9, G_alt=float(np.mean(Gsym)))


# ----------------------------------------------------------------------------- structure
def structure(P):
    N = P["N"]
    cnt = np.bincount(np.r_[P["i"], P["j"]], minlength=N)
    V2 = P["V2"]
    stiff = np.abs(V2) > 1e-3 * np.abs(V2).max()
    cnt_eff = np.bincount(np.r_[P["i"][stiff], P["j"][stiff]], minlength=N)
    nonrat = cnt >= 4
    return dict(z=cnt[nonrat].mean(), z_eff=cnt_eff[nonrat].mean(), n_rattler=int((~nonrat).sum()),
                epot=P["V"].sum() / N, x=P["r"] / (XCUT * P["s"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=("poly", "m2", "minf"))
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--modes", choices=("none", "dense", "sparse", "gpu"), default="none")
    ap.add_argument("--k", type=int, default=200)
    ap.add_argument("--out", default=None, help="npz file with per-IS results")
    a = ap.parse_args()
    res = []
    for fn in a.configs:
        x, q, L = read_config(fn)
        P = pairs(x, q, L, a.model)
        H = hessian(P)
        st = structure(P)
        mo = moduli(P, H)
        row = dict(file=fn, **{k: v for k, v in st.items() if k != "x"}, **mo)
        if a.modes != "none":
            lam, w, pr, w1, nz, nneg, lmin = modes(H, P["N"], a.modes, a.k, return_neg=True)
            row.update(w=w, pr=pr, w1=w1, n_zero=nz, n_neg=nneg, lam_min=lmin)
        row["x_hist"] = np.histogram(st["x"], bins=100, range=(0.5, 1.0))[0]
        res.append(row)
        print(f"{os.path.basename(fn)}: E={st['epot']:.6f} K={mo['K']:.3f} G={mo['G']:.3f} "
              f"G/K={mo['G']/mo['K']:.4f} p={mo['p']:.3f} z={st['z']:.2f} z_eff={st['z_eff']:.2f}"
              + (f" lam_min={row['lam_min']:.2e}" if a.modes != "none" else ""), flush=True)
    if a.out:
        keys = [k for k in res[0] if k not in ("file",)]
        np.savez(a.out, files=[r["file"] for r in res],
                 **{k: np.array([r[k] for r in res], dtype=object if k in ("w", "pr", "w1", "Gxyz") else None)
                    for k in keys})
