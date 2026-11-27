#!/usr/bin/env python3
"""Aggregate inherent-structure observables for several models and compare.

For each model directory (containing IS_*.dump from scripts/make_is.sh):
  E_IS, p, K, G, G/K, nu, p/K, z, z_eff, (both moduli conventions), g(x),
  low-frequency spectrum + participation ratio (dense diagonalisation).
Errors: standard error of the mean over IS; for ratios, bootstrap over IS
(ratio of means, as in glass_taper/moduli.py), and mean of per-IS ratios.

Usage: is_summary.py OUTPREFIX model:DIR [model:DIR ...] [--modes dense|partial|sparse|none]
       [--frac 0.1] [--k 300] [--jobs 4] [--cache DIR [--part I/N]]   (modes: dense partial sparse none energy)
  dense   all modes (N <= ~6000; needed for the PR-of-all-modes figure)
  partial lowest frac*3N modes, LAPACK dsyevr (N >= 3000; fits N = 12000 in ~12 GB)
  sparse  lowest k modes, ARPACK shift-invert
  none    no modes (moduli still computed)
  energy  E_IS, p and contacts only, no Hessian (K, G are NaN): Fig. 9 at N up to 12000 in seconds per minimum
--cache keeps each IS's result in DIR (one directory per summary), so a stopped run resumes; with --part I/N a run
only fills the cache with every N-th IS from the I-th (one job-list line per part on the cluster, 12 h limit), and a
final run without --part reads them all and writes the npz.
"""
import argparse
import glob
import os
import pickle
import sys
if "--jobs" in sys.argv:                      # parallel workers: one BLAS thread each (set before numpy)
    for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
from hessian import read_config, pairs, hessian, moduli, structure, modes  # noqa: E402

KEYS = ["epot", "p", "K", "G", "K_alt", "G_alt", "z", "z_eff", "n_rattler"]


def analyse_one(args):
    """Everything for one IS file (one worker task); a result already in the cache directory is reused."""
    fn, model, mode, k, frac, cache = args
    cf = os.path.join(cache, os.path.relpath(fn).replace(os.sep, "%") + ".pkl") if cache else None
    if cf and os.path.exists(cf):
        with open(cf, "rb") as f:
            return pickle.load(f)
    x, q, L = read_config(fn)
    P = pairs(x, q, L, model)
    st = structure(P)
    xh = np.histogram(st["x"], bins=120, range=(0.4, 1.0))[0]
    if mode == "energy":                      # no Hessian: its factorisation for the moduli is ~6 min per minimum at N = 12000
        p = np.sum(-P["V1"] * P["r"]) / (3 * L ** 3)
        row = [st["epot"], p] + [np.nan] * 4 + [st["z"], st["z_eff"], st["n_rattler"]]
        md = None
    else:
        H = hessian(P)
        mo = moduli(P, H)
        row = [st["epot"], mo["p"], mo["K"], mo["G"], mo["K_alt"], mo["G_alt"], st["z"], st["z_eff"], st["n_rattler"]]
        md = modes(H, P["N"], mode, k, frac=frac, return_neg=True)[1:] if mode != "none" else None
    out = (row, xh, md, P["N"], len(x) / L ** 3)
    if cf:                                    # write, then rename: a job killed at the time limit leaves no half file
        with open(cf + ".tmp", "wb") as f:
            pickle.dump(out, f)
        os.replace(cf + ".tmp", cf)
    return out


def analyse_dir(model, d, mode, k, frac=0.1, jobs=1, cache=None, part=None):
    files = sorted(glob.glob(os.path.join(d, "IS_*.dump")))
    if not files:
        sys.exit(f"no IS_*.dump in {d}")
    if part:                                  # (i, n): every n-th file from the i-th
        files = files[part[0] - 1::part[1]]
    tasks = [(fn, model, mode, k, frac, cache) for fn in files]
    if jobs > 1:
        from multiprocessing import Pool
        with Pool(jobs) as pool:                         # imap keeps the file order
            out = list(pool.imap(analyse_one, tasks, chunksize=4))
    else:
        out = [analyse_one(t) for t in tasks]
    rows = [o[0] for o in out]; xs = [o[1] for o in out]
    ws, prs, w1s, nzs, negs = [], [], [], [], []
    for o in out:
        if o[2] is not None:
            w, pr, w1, nz, nneg, lmin = o[2]
            ws.append(w); prs.append(pr); w1s.append(w1); nzs.append(nz); negs.append((nneg, lmin))
    return files, np.array(rows), np.array(xs), ws, prs, w1s, nzs, negs, out[-1][3], out[-1][4]


def boot_ratio(a, b, nb=4000, rng=np.random.default_rng(0)):
    n = len(a)
    idx = rng.integers(n, size=(nb, n))
    r = a[idx].mean(1) / b[idx].mean(1)
    return a.mean() / b.mean(), r.std()


def nu_of(K, G):
    return (3 * K - 2 * G) / (2 * (3 * K + G))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("specs", nargs="+")
    ap.add_argument("--modes", default="dense")
    ap.add_argument("--k", type=int, default=300)
    ap.add_argument("--frac", type=float, default=0.1, help="fraction of modes for --modes partial")
    ap.add_argument("--jobs", type=int, default=1, help="parallel worker processes (one BLAS thread each)")
    ap.add_argument("--cache", help="directory for per-IS results (one per summary); reused, so a stopped run resumes")
    ap.add_argument("--part", help="I/N: only every N-th IS from the I-th, into --cache, no npz")
    a = ap.parse_args()
    part = tuple(int(v) for v in a.part.split("/")) if a.part else None
    if part and not a.cache:
        sys.exit("--part needs --cache")
    if a.cache:
        os.makedirs(a.cache, exist_ok=True)

    res = {}
    for spec in a.specs:
        model, d = spec.split(":")
        if part:
            n = len(analyse_dir(model, d, a.modes, a.k, a.frac, a.jobs, a.cache, part)[0])
            print(f"{model}: part {a.part}, {n} IS in {a.cache}")
            continue
        files, R, X, W, PR, W1, NZ, NEG, N, rho = analyse_dir(model, d, a.modes, a.k, a.frac, a.jobs, a.cache)
        nsad = sum(1 for n, _ in NEG if n > 0)
        if NEG:
            print(f"{model}: {nsad} of {len(files)} IS are (quasi-)saddles (negative eigenvalues); "
                  "they are kept in the npz and excluded by figlib.Ensemble")
        ok = np.array([n == 0 for n, _ in NEG]) if NEG else np.ones(len(files), bool)   # table: minima only
        res[model] = dict(R=R[ok], X=X[ok], W=[w for w, o in zip(W, ok) if o] if W else W,
                          PR=[p for p, o in zip(PR, ok) if o] if PR else PR, N=N, n=int(ok.sum()))
        np.savez(f"{a.out}_{model}.npz", R=R, keys=KEYS, X=X, files=files, N=N, rho=rho, model=model,
                 W=np.array(W, dtype=object), PR=np.array(PR, dtype=object),
                 W1=np.array(W1, dtype=object), NZ=np.array(NZ),
                 NNEG=np.array([n for n, _ in NEG], int), LMIN=np.array([l for _, l in NEG], float))

    if part:
        sys.exit(0)
    lines = []
    hdr = "| quantity | " + " | ".join(f"{m} (n={res[m]['n']}, N={res[m]['N']})" for m in res) + " |"
    lines += [hdr, "|---|" + "---|" * len(res)]

    def fmt(v, e):
        return f"{v:.4f} ± {e:.4f}"

    def row(name, fn):
        lines.append(f"| {name} | " + " | ".join(fn(res[m]["R"]) for m in res) + " |")

    col = {k: i for i, k in enumerate(KEYS)}
    sem = lambda v: v.std(ddof=1) / np.sqrt(len(v))
    for k, name in [("epot", "E_IS / N"), ("p", "pressure p"), ("K", "bulk modulus K"),
                    ("G", "shear modulus G"), ("z", "coordination z"), ("z_eff", "z_eff (stiff contacts)"),
                    ("n_rattler", "rattlers (<4 contacts)")]:
        row(name, lambda R, k=k: fmt(R[:, col[k]].mean(), sem(R[:, col[k]])))
    row("**G/K** (ratio of means)", lambda R: fmt(*boot_ratio(R[:, col["G"]], R[:, col["K"]])))
    row("G/K (mean of per-IS ratios)", lambda R: fmt((R[:, col["G"]] / R[:, col["K"]]).mean(),
                                                     sem(R[:, col["G"]] / R[:, col["K"]])))
    row("Poisson ratio ν", lambda R: f"{nu_of(R[:, col['K']].mean(), R[:, col['G']].mean()):.4f}")
    row("p/K", lambda R: fmt(*boot_ratio(R[:, col["p"]], R[:, col["K"]])))
    row("K' = X(I)/9 (moduli.py convention)", lambda R: fmt(R[:, col["K_alt"]].mean(), sem(R[:, col["K_alt"]])))
    row("G' = X(sym shear) (moduli.py convention)", lambda R: fmt(R[:, col["G_alt"]].mean(), sem(R[:, col["G_alt"]])))
    row("G'/K' (moduli.py convention)", lambda R: fmt(*boot_ratio(R[:, col["G_alt"]], R[:, col["K_alt"]])))

    # g(x) first peak
    ctr = np.linspace(0.4, 1.0, 121); ctr = 0.5 * (ctr[1:] + ctr[:-1])
    lines.append("| g(x) first-peak position | " + " | ".join(
        f"{ctr[np.argmax(res[m]['X'].sum(0))]:.3f}" for m in res) + " |")
    table = "\n".join(lines)
    print(table)
    open(f"{a.out}_table.md", "w").write(table + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = {"poly": "#2a9d8f", "m2": "#e76f51", "minf": "#577590"}
    nplot = 3 if a.modes not in ("none", "energy") else 1
    fig, ax = plt.subplots(1, nplot, figsize=(4.2 * nplot, 3.6))
    ax = np.atleast_1d(ax)
    for m in res:
        h = res[m]["X"].sum(0).astype(float)
        dx = ctr[1] - ctr[0]
        # normalise as a radial distribution in x (divide by x^2 shell factor)
        h = h / (h.sum() * dx) / ctr ** 2
        ax[0].plot(ctr, h / h[ctr > 0.8].mean(), label=m, c=cols.get(m))
    ax[0].set_xlabel("x = r / r_c"); ax[0].set_ylabel("g(x) (arb.)"); ax[0].legend()
    if nplot == 3:
        for m in res:
            w = np.concatenate(res[m]["W"]); pr = np.concatenate(res[m]["PR"])
            N = res[m]["N"]
            ax[1].loglog(w, pr * N - 1, ".", ms=2, alpha=0.4, c=cols.get(m), label=m)
            ws = np.sort(w)
            Fw = np.arange(1, len(ws) + 1) / (3 * N * res[m]["n"])
            ax[2].loglog(ws, Fw, c=cols.get(m), label=m)
        ax[1].axhline(2e-3, ls="--", c="k", lw=0.8)
        ax[1].set_xlabel("ω"); ax[1].set_ylabel("PR·N − 1")
        ax[2].set_xlabel("ω"); ax[2].set_ylabel("F(ω) (lowest modes)"); ax[2].legend()
    fig.tight_layout()
    fig.savefig(f"{a.out}.png", dpi=140)
