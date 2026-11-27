#!/usr/bin/env python3
"""Find (quasi-)saddles among the IS of existing summaries, without redoing the summaries.

A quench that stops short of a minimum leaves negative Hessian eigenvalues. Older summaries
(before is_summary stored NNEG) folded those into the zero eigenspace, so they cannot be told apart
from the npz. This tool recomputes only the few lowest eigenvalues of each IS listed in a summary
(ARPACK shift-invert around sigma = -1, so negative eigenvalues come first) and writes a sidecar
<summary>_saddles.npz (files, NNEG, LMIN, NZERO; NNEG counts only the negative eigenvalues among
the k returned, so it is a lower bound — the classification minimum/saddle is what matters). figlib.Ensemble and analysis/properties.py read it
and exclude the saddles by default.
Criterion: lambda < -1e-8 lambda_max (the same tolerance that defines the zero eigenspace).

Usage (repo root; the IS paths stored in the summary are relative to it)
  python analysis/saddles.py results/rho1_N1500_m2.npz results/rho1_N1500_minf.npz --jobs 4
  python analysis/saddles.py results/rho1_N1500q_m2.npz --jobs 4        # 16384 IS, ~1 h on 4 workers
"""
import argparse
import os
import sys

if "--jobs" in sys.argv:                      # one BLAS thread per worker
    for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"
import numpy as np
import scipy.sparse.linalg as spla

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
from hessian import read_config, pairs, hessian  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figlib import model_of  # noqa: E402

ZERO_TOL = 1e-8


def lowest(args):
    fn, model, k = args
    x, q, L = read_config(fn)
    H = hessian(pairs(x, q, L, model))
    lmax = spla.eigsh(H, k=1, which="LA", return_eigenvectors=False)[0]
    lam = np.sort(spla.eigsh(H, k=k, sigma=-1.0, which="LM", return_eigenvectors=False))
    neg = lam < -ZERO_TOL * lmax
    zero = np.abs(lam) <= ZERO_TOL * lmax
    return int(neg.sum()), float(lam[0]), int(zero.sum())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("npz", nargs="+")
    ap.add_argument("--k", type=int, default=10, help="eigenvalues nearest sigma = -1 (default 10)")
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args()
    for path in a.npz:
        d = np.load(path, allow_pickle=True)
        files = [str(f) for f in d["files"]]
        model = str(d["model"]) if "model" in d.files else model_of(path)   # older summaries: from the name
        if model not in ("poly", "m2", "minf"):
            print(f"{path}: cannot tell the model (got {model!r}); skipped"); continue
        tasks = [(f, model, a.k) for f in files]
        if a.jobs > 1:
            from multiprocessing import Pool
            with Pool(a.jobs) as pool:
                out = list(pool.imap(lowest, tasks, chunksize=4))
        else:
            out = [lowest(t) for t in tasks]
        nneg = np.array([o[0] for o in out]); lmin = np.array([o[1] for o in out])
        side = path[:-4] + "_saddles.npz"
        np.savez(side, files=np.array(files), NNEG=nneg, LMIN=lmin, NZERO=np.array([o[2] for o in out]))
        bad = np.nonzero(nneg > 0)[0]
        print(f"{path}: {len(bad)} of {len(files)} IS are (quasi-)saddles -> {side}")
        for i in bad[:20]:
            print(f"  {os.path.basename(files[i])}: {nneg[i]} negative, lambda_min = {lmin[i]:.3e}")
        if len(bad) > 20:
            print(f"  ... {len(bad) - 20} more")
