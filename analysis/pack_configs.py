#!/usr/bin/env python3
"""Configurations for the data record (Felix, 24 Nov: parents + the N = 1500 CG minima), one compressed npz per set:

    python3 analysis/pack_configs.py OUT.npz "GLOB" [--every K]

GLOB: LAMMPS data files (parents, e.g. runs/preprint/N1500/minf/t*/traj1_snap*.data) or dumps (minima, e.g.
runs/preprint/N1500/minf/qc_cg/r*/IS_*.dump). Stored, sorted by file name:
  x      (n, N, 3) float32   positions in [0, L)          q    (n, N) float32   diameters (sigma_i)
  L      (n,) float64        box lengths                   files (n,) str       source path (parent = analysis.parents)
float32 keeps about 7 digits (enough for g(r), S(q) and as a start for re-minimising);
store float64 with --double for an exact copy of the minima (twice the size).
"""
import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
from hessian import read_config  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("pattern")
ap.add_argument("--every", type=int, default=1, help="keep every K-th file (a quick test)")
ap.add_argument("--double", action="store_true")
a = ap.parse_args()
files = sorted(glob.glob(a.pattern))[::a.every]
if not files:
    sys.exit(f"no files match {a.pattern}")
dt = np.float64 if a.double else np.float32
xs, qs, Ls = [], [], []
for k, f in enumerate(files):
    x, q, L = read_config(f)
    if xs and len(q) != len(qs[0]):
        sys.exit(f"{f}: N = {len(q)}, expected {len(qs[0])}")
    xs.append(x.astype(dt)); qs.append(q.astype(np.float32)); Ls.append(L)
    if (k + 1) % 1000 == 0:
        print(f"  {k + 1} / {len(files)}", file=sys.stderr)
np.savez_compressed(a.out, x=np.array(xs), q=np.array(qs), L=np.array(Ls), files=np.array(files))
print(f"{a.out}: {len(files)} configurations, N = {len(qs[0])}")
