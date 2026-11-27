#!/usr/bin/env python3
"""Low-frequency mode diagnostics for a set of IS.
Checks: zero modes (translations; extra zero modes from free particles),
overlap of the zero-eigenspace with rigid translations, and for all modes
below omega_max: PR*N-1, weight on the most displaced particle (w1),
number of interacting neighbours of that particle.
Usage: mode_diagnostics.py MODEL OUT.npz IS_files..."""
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
from hessian import read_config, pairs, hessian
model, out, files = sys.argv[1], sys.argv[2], sys.argv[3:]
WMAX = 0.6
rows = []; zero_info = []
for fn in files:
    x, q, L = read_config(fn); P = pairs(x, q, L, model); N = P["N"]
    lam, vec = np.linalg.eigh(hessian(P).toarray())
    nzero = int(np.sum(lam < 1e-8))
    Tb = np.zeros((3 * N, 3)); 
    for a in range(3): Tb[a::3, a] = 1 / np.sqrt(N)
    Z = vec[:, :nzero]
    trans_captured = np.linalg.norm(Z.T @ Tb, axis=0)   # 1 = translation fully inside zero space
    cnt = np.bincount(np.r_[P["i"], P["j"]], minlength=N)
    zero_info.append((fn, nzero, trans_captured.min(), int(np.sum(cnt == 0)), lam[nzero] if nzero < len(lam) else np.nan))
    e2 = (vec.reshape(N, 3, -1) ** 2).sum(1)
    pr = e2.sum(0) ** 2 / (N * (e2 ** 2).sum(0))
    # genuine vibrational modes: remove the whole zero eigenspace
    for k in range(nzero, 3 * N):
        w = np.sqrt(lam[k])
        if w > WMAX: break
        top = np.argmax(e2[:, k])
        rows.append((w, pr[k] * N - 1, e2[top, k], cnt[top], files.index(fn)))
rows = np.array(rows)
np.savez(out, rows=rows, zero=np.array(zero_info, dtype=object))
zi = np.array([(z[1], z[2], z[3]) for z in zero_info], float)
print(f"{model}: {len(files)} IS; zero modes per IS: {dict(zip(*np.unique(zi[:,0], return_counts=True)))}; "
      f"min translation capture {zi[:,1].min():.6f}; IS with isolated particles: {int((zi[:,2]>0).sum())}")
print(f"  modes with omega < {WMAX}: {len(rows)}")
for lo, hi in ((0, 1e-3), (1e-3, 2e-3), (2e-3, 1e-2), (1e-2, 0.1), (0.1, 1), (1, 1e9)):
    s = (rows[:, 1] >= lo) & (rows[:, 1] < hi)
    if s.any():
        print(f"  PR*N-1 in [{lo:g},{hi:g}): n={s.sum():4d}  w1 median={np.median(rows[s,2]):.4f} min={rows[s,2].min():.4f}  "
              f"contacts of top particle: {dict(zip(*np.unique(rows[s,3].astype(int), return_counts=True)))}  omega range [{rows[s,0].min():.3g},{rows[s,0].max():.3g}]")
