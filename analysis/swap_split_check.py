#!/usr/bin/env python3
"""Swap MC, m2 vs poly at low T (Fig. 4): is the split carried by independent trajectories?

For every swap state of m2 and poly at T <= TMAX it lists each sample's tau_alpha, the tau of its first and second
half (a steady rise from first to second half would mean the trajectory is still ageing), and how long the window is
in units of tau. Samples that continue an earlier one (their s_eq.data is byte-identical to that sample's
s_final.data, as in jobs_angell_swap_pass.py) are grouped into one trajectory. The state's tau is then the mean over
trajectories (each the mean of its windows) with the standard error over trajectories, and the last table gives
poly/m2 on that basis next to the plain per-sample numbers the figure uses.

Run from the repo:  python3 swap_split_check.py [ROOT (runs/dyn_preprint/rho1)] [TMAX (0.08)]
Reads only; writes nothing.
"""
import filecmp
import glob
import os
import sys

import numpy as np

sys.path.insert(0, "analysis")
import figlib as fl  # noqa: E402

R = sys.argv[1] if len(sys.argv) > 1 else "runs/dyn_preprint/rho1"
TMAX = float(sys.argv[2]) if len(sys.argv) > 2 else 0.08


def tau_of(fn):
    a = np.loadtxt(fn)
    return fl._tau_alpha(a[:, 0], a[:, 1]), a[:, 0].max()


states = {}
for m in ("m2", "poly"):
    for d in sorted(glob.glob(f"{R}/swap/{m}/T*")):
        T = float(os.path.basename(d)[1:])
        if T > TMAX + 1e-9:
            continue
        samples = sorted((os.path.dirname(f) for f in glob.glob(f"{d}/s*/s.fs.av")),
                         key=lambda s: int(os.path.basename(s)[1:]))
        traj, rows = {}, []
        for s in samples:
            name, parent = os.path.basename(s), None
            for t in samples:
                if t != s and os.path.isfile(f"{t}/s_final.data") and os.path.isfile(f"{s}/s_eq.data") \
                        and filecmp.cmp(f"{s}/s_eq.data", f"{t}/s_final.data", shallow=False):
                    parent = os.path.basename(t)
            traj[name] = traj.get(parent, parent) if parent else name
            tau, tmax = tau_of(f"{s}/s.fs.av")
            half = [tau_of(f"{s}/s.fs.{h}")[0] if os.path.isfile(f"{s}/s.fs.{h}") else np.nan for h in ("beg", "end")]
            rows.append((name, traj[name], tau, half[0], half[1], tmax / tau))
        states[(m, T)] = rows

print("model  T      sample traj   tau      1st half  2nd half  window/tau")
for (m, T), rows in sorted(states.items(), key=lambda kv: (kv[0][1], kv[0][0])):
    for name, tr, tau, tb, te, w in rows:
        print(f"{m:5s} {T:.3f}  {name:5s} {tr:5s} {tau:9.1f} {tb:9.1f} {te:9.1f} {w:8.1f}")

print("\nper trajectory (mean of its windows), then the state")
summary = {}
for (m, T), rows in sorted(states.items(), key=lambda kv: (kv[0][1], kv[0][0])):
    by = {}
    for name, tr, tau, *_ in rows:
        by.setdefault(tr, []).append(tau)
    means = np.array([np.nanmean(v) for v in by.values()])
    k = len(means)
    se = means.std(ddof=1) / np.sqrt(k) if k > 1 else np.nan
    plain = np.array([r[2] for r in rows])
    summary[(m, T)] = (means.mean(), se, k, np.nanmean(plain), len(plain))
    print(f"{m:5s} {T:.3f}  " + "  ".join(f"{tr}:{np.nanmean(v):.0f}({len(v)}w)" for tr, v in by.items())
          + f"  -> {means.mean():.1f} +- {se:.1f} from {k} trajectories")

print("\npoly/m2   by trajectories               plain mean over samples (as in the figure)")
for T in sorted({T for _, T in summary}):
    if ("m2", T) in summary and ("poly", T) in summary:
        a, b = summary[("m2", T)], summary[("poly", T)]
        r = b[0] / a[0]
        e = r * np.sqrt((a[1] / a[0]) ** 2 + (b[1] / b[0]) ** 2) if a[2] > 1 and b[2] > 1 else np.nan
        print(f"T {T:.3f}  {r:5.2f} +- {e:4.2f}  (m2 {a[2]} traj, poly {b[2]} traj)     {b[3] / a[3]:5.2f}  "
              f"(m2 {a[4]} samples, poly {b[4]} samples)")
