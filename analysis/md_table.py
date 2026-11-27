#!/usr/bin/env python3
"""tau_alpha table of MD state points run with the Fig. 4 protocol (scripts/jobs_md_ladder.py): per state the measured
continuation runs <root>/rho<RHO>/md/<model>/T<T>/s<k> (tau_alpha of each run where F_s = 1/e, mean +- SEM over runs),
and, with --first-root, the first runs of the same trajectories as a check (cont/first ~ 1: no ageing left).

Prints a check table and writes the rows in the Fig. 4 table format (model rho T kind tau err tau_red n reliable),
which angell_lines.py, plot_mirror.py and jobs_md_ladder.py --tau-table read. reliable = lags reach 5 tau_alpha.

Usage (repo root):
  python analysis/md_table.py --rho 1.2 --root runs/dyn_preprint --first-root runs/dyn_preprint_first \\
      --out figures/rho12_md.txt
"""
import argparse
import glob
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figlib as fl  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--rho", type=float, required=True)
ap.add_argument("--root", default="runs/dyn_preprint")
ap.add_argument("--first-root", default=None)
ap.add_argument("--models", nargs="+", default=["poly", "m2", "minf"])
ap.add_argument("--min-runs", type=int, default=2, help="leave out states with fewer finished runs")
ap.add_argument("--out", default=None)
a = ap.parse_args()


def runs(d):
    """{k: (tau, longest lag)} of the finished runs s<k> in state folder d."""
    out = {}
    for p in glob.glob(f"{d}/s*"):
        m = re.fullmatch(r"s(\d+)", os.path.basename(p))
        if m and os.path.isfile(f"{p}/DONE") and os.path.isfile(f"{p}/s.fs.av"):
            x = np.loadtxt(f"{p}/s.fs.av")
            out[int(m.group(1))] = (fl._tau_alpha(x[:, 0], x[:, 1]), x[:, 0].max())
    return out


rows = []
print(f"{'model':5s} {'T':>6s} {'tau (cont)':>20s} {'n':>3s} {'tau (first)':>12s} {'cont/first':>10s} {'lags/tau':>8s}")
for m in a.models:
    states = sorted(glob.glob(f"{a.root}/rho{a.rho:g}/md/{m}/T*"), key=lambda d: -float(os.path.basename(d)[1:]))
    for d in states:
        T = float(os.path.basename(d)[1:])
        c = runs(d)
        tc = np.array([v[0] for v in c.values()])
        if len(tc) < a.min_runs or not np.isfinite(tc).all():
            print(f"{m:5s} {T:6.3f} {'(' + str(len(tc)) + ' runs done)':>20s}")
            continue
        mc, ec = tc.mean(), tc.std(ddof=1) / np.sqrt(len(tc))
        lag = min(v[1] for v in c.values()) / mc
        rat = mf = np.nan
        if a.first_root:
            f = runs(d.replace(a.root, a.first_root, 1))
            tf = np.array([f[k][0] for k in c if k in f])
            if len(tf):
                mf = tf.mean(); rat = mc / mf
        print(f"{m:5s} {T:6.3f} {mc:10.3f} +- {ec:7.3f} {len(tc):3d} {mf:12.3f} {rat:10.2f} {lag:8.1f}")
        rows.append(f"{m:6s} {a.rho:5g} {T:6.3f} {'md':>5s} {mc:9.3f} {ec:7.3f} {mc * np.sqrt(T):8.3f} "
                    f"{len(tc):3d} {bool(lag >= 5)}")
if a.out:
    with open(a.out, "w") as fh:
        fh.write(f"# model rho T kind tau err tau_red n reliable (MD continuation runs, {a.root}, rho = {a.rho:g})\n")
        fh.write("\n".join(rows) + "\n")
    print(f"{len(rows)} rows in {a.out}")
