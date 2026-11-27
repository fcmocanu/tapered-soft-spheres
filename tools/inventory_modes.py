#!/usr/bin/env python3
"""Inventory of the original (preprint) mode files, e.g. ../models/eigendata_<model>.npz with
arr_0 = eigenvalues (omega^2) and arr_1 = participation ratios, all minima concatenated.

Quick pass (headers only, seconds): arrays, shapes, dtypes, and the number of minima if the file holds whole
spectra per minimum (length / 3N, or / (3N - 3) when the 3 zero modes were dropped, as in the preprint files). With --full, each file is loaded once (~1.2 GB) and the script also reports:
  - zero modes (|lambda| < 1e-10): 3 per minimum for full spectra -> independent count of minima
  - negative eigenvalues below -1e-10 (quasi-saddles) and how many "minima" would carry them
  - omega range, PR*N - 1 below the floor (2N-3)/(N^2-3N+3) and below eps = 2e-3 and 1 (rattler-like modes)
  - whether the array splits into sorted blocks of 3N (or 3N - 3) values, i.e. is stored minimum by minimum
    (what a per-minimum bootstrap, or per-parent if the minima are in parent order, would need)

Usage: python tools/inventory_modes.py ../models/eigendata_*.npz --N 1500 [--full]
       (N is taken from a number >= 500 in the file name if present, else --N)
"""
import argparse
import re
import zipfile

import numpy as np


def headers(path):
    out = {}
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            with z.open(name) as f:
                v = np.lib.format.read_magic(f)
                shape, fortran, dtype = (np.lib.format.read_array_header_1_0(f) if v == (1, 0)
                                         else np.lib.format.read_array_header_2_0(f))
            out[name[:-4] if name.endswith(".npy") else name] = (shape, dtype)
    return out


def n_of(path, default):
    m = [int(x) for x in re.findall(r"(\d+)", path.split("/")[-1]) if int(x) >= 500]
    return m[0] if m else default


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("npz", nargs="+")
    ap.add_argument("--N", type=int, default=1500)
    ap.add_argument("--full", action="store_true")
    a = ap.parse_args()
    for p in a.npz:
        N = n_of(p, a.N)
        H = headers(p)
        print(f"\n{p}  (N = {N})")
        for k, (shape, dt) in H.items():
            size = int(np.prod(shape))
            txt = []
            for lab, m in (("3N", 3 * N), ("3N-3", 3 * N - 3)):
                if size % m == 0:
                    txt.append(f"= {size // m:,} x {lab}")
            print(f"  {k}: shape {shape}, {dt}, {size:,} values " + (", ".join(txt) if txt else
                  f"(not a whole number of 3N or 3N-3 blocks: {size / (3 * N - 3):,.3f} x 3N-3)"))
        if not a.full:
            continue
        d = np.load(p)
        lam, pr = d["arr_0"].ravel(), d["arr_1"].ravel()
        zero = np.abs(lam) < 1e-10
        neg = lam < -1e-10
        print(f"  zero modes: {zero.sum():,} (= {zero.sum() / 3:,.1f} minima at 3 per minimum)")
        print(f"  negative eigenvalues < -1e-10: {neg.sum():,}" + (f", most negative {lam.min():.3e}" if neg.any() else ""))
        w = np.sqrt(lam[lam > 1e-10])
        print(f"  omega range {w.min():.4g} .. {w.max():.4g}")
        floor = (2 * N - 3) / (N * N - 3 * N + 3)
        x = pr[lam > 1e-10] * N - 1
        for lab, eps in (("floor", floor), ("2e-3", 2e-3), ("1", 1.0)):
            print(f"  modes with PR*N - 1 <= {lab} ({eps:.3g}): {(x <= eps).sum():,}")
        for m, lab in ((3 * N, "3N"), (3 * N - 3, "3N-3")):
            if lam.size % m:
                continue
            B = lam.reshape(-1, m)
            drops = int((np.diff(lam) < 0).sum())
            srt = bool((np.diff(B, axis=1) >= 0).all())
            print(f"  as {B.shape[0]:,} blocks of {lab}: each block sorted ascending: {srt}; descents in the whole "
                  f"array: {drops:,} (= n_blocks - 1 = {B.shape[0] - 1:,} if stored minimum by minimum)")
            if neg.any():
                print(f"  blocks with a negative eigenvalue: {int((B < -1e-10).any(1).sum())}")
        del d, lam, pr
