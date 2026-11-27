#!/usr/bin/env python3
"""Print make_dyn.sh job lines (one per sample) for a set of state points, to feed
`xargs -P NCORES -d '\\n' -I{} bash -c '{}'`.

tau_alpha estimates (they set the dump grid and the run length, ~(NTW - 1 + TMAX) tau_est):
  --tau T1 T2 ...     given explicitly, one per temperature; or
  --from runs/dyn     interpolated (log tau linear in 1/T, extrapolated from the two nearest
                      points) from the states already measured in that folder for the same
                      model, density and mode; a state measured there is used directly.
Swap equilibration time: --teq, or by default max(200, 20 tau_swap) with tau_swap taken from
the swap states in --from (600 if unknown).

Example (first scan, one sample per state, rough guesses):
  scripts/dyn_jobs.py --models poly m2 minf --mode md --T 0.30 0.25 0.22 0.20 0.18 \\
      --tau 1 2.5 5 10 30 --samples 1 > runs/jobs_dyn_scan.txt
Production from the scan (8 samples):
  scripts/dyn_jobs.py --models poly m2 minf --mode md --T 0.30 0.25 0.22 0.20 0.18 0.17 \\
      --from runs/dyn --samples 8 > runs/jobs_dyn_md.txt
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "analysis"))

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--models", nargs="+", default=["poly", "m2", "minf"])
ap.add_argument("--mode", choices=["md", "swap"], required=True)
ap.add_argument("--T", type=float, nargs="+", required=True)
ap.add_argument("--tau", type=float, nargs="+", default=None)
ap.add_argument("--from", dest="src", default=None)
ap.add_argument("--rho", type=float, default=1.0)
ap.add_argument("--N", type=int, default=1500)
ap.add_argument("--samples", type=int, default=8)
ap.add_argument("--first-sample", type=int, default=1)
ap.add_argument("--teq", type=float, default=None)
ap.add_argument("--root", default="runs/dyn")
ap.add_argument("--seed0", type=int, default=50000)
ap.add_argument("--env", default="", help="extra environment for every line, e.g. 'NTW=30 TMAX=30'")
a = ap.parse_args()

S = []
if a.src:
    import figlib as fl
    S = [s for s in fl.states_from_tree(a.src) if np.isclose(s["rho"], a.rho) and np.isfinite(s["tau"])]


def estimate(model, kind, T):
    pts = sorted([(1 / s["T"], np.log(s["tau"])) for s in S if s["model"] == model and s["kind"] == kind],
                 key=lambda p: p[0])
    for x, y in pts:
        if np.isclose(x, 1 / T):
            return float(np.exp(y))
    if len(pts) < 2:
        return None
    x = np.array([p[0] for p in pts]); y = np.array([p[1] for p in pts])
    k = np.argsort(np.abs(x - 1 / T))[:2]
    c = np.polyfit(x[k], y[k], 1)
    return float(np.exp(np.polyval(c, 1 / T)))


if a.tau and len(a.tau) != len(a.T):
    sys.exit("--tau needs one value per temperature")
out = []
for m in a.models:
    for k, T in enumerate(a.T):
        tau = a.tau[k] if a.tau else estimate(m, a.mode, T)
        if tau is None:
            sys.exit(f"no tau estimate for {m} {a.mode} T={T}: give --tau or scan first")
        teq = a.teq
        if teq is None:
            ts = estimate(m, "swap", T) if S else None
            teq = max(200.0, 20 * ts) if ts else 600.0
        for smp in range(a.first_sample, a.first_sample + a.samples):
            # same seed for the three models (same initial configuration), distinct per sample and T
            seed = a.seed0 + 10000 * smp + int(round(T * 1000)) + (5000 if a.mode == "swap" else 0)
            d = f"{a.root}/rho{a.rho:g}/{a.mode}/{m}/T{T:.3f}/s{smp}"
            env = f"RHO={a.rho:g} " + (a.env + " " if a.env else "")
            out.append((tau, f"{env}scripts/make_dyn.sh {m} {a.N} {T:g} {a.mode} {tau:.4g} {teq:.4g} {d} {seed}"))
# longest runs first, so the batch finishes as early as possible on a fixed number of cores
for tau, line in sorted(out, key=lambda p: -p[0]):
    print(line)
