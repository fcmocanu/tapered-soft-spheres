#!/usr/bin/env python3
"""Write runs/jobs_angell_preprint.txt: Fig. 4 in the preprint's convention (diameters not rescaled, NORESCALE=1),
N = 1500, rho = 1, three models, one sample per state (as in the preprint), longest jobs first.

  MD   T = 1.0 0.7 0.5 0.4 0.3 0.25 0.22 0.2 0.18 0.16 0.14 0.13 0.12 0.11 0.10   (15, 1/T = 1-10)
  swap T = 0.6 0.4 0.3 0.25 0.2 0.17 0.15 0.135 0.12 0.11 0.1 0.09 0.08 0.075 0.07 0.065 0.06   (17)

tau_alpha estimates (they set the dump grid and the run length) come from the preprint's own Fig. 4 (digitised) and
our preprint-convention test runs. Run length (NTW - 1 + TMAX) tau: 39 tau for tau < 300, 19 tau for 300-1000,
~9 tau (NTW = 4, TMAX = 6) above 1000 -- still long enough for tau_alpha and the first/second-half ageing check.
Swap equilibration before production: TEQ = max(600, 20 tau_swap(T)) (10 tau_swap above tau_swap = 300).
Output runs/dyn_preprint/rho1/<md|swap>/<model>/T<T>/s1 (plot: plot_dynamics.py fig.png runs/dyn_preprint --panels tau).
Cost ~140 core-hours; the longest jobs are MD T = 0.10 (~20-28 h per model) and swap T = 0.06 (~15 h, m2 and poly).
Usage: python3 scripts/jobs_angell_preprint.py cheap|slow|all
  cheap: everything except MD T <= 0.11 and swap T <= 0.065 (84 jobs, ~30 core-hours): the Angell plot within a day
  slow:  those lowest-T states (12 jobs, ~100 core-hours, 15-23 h each for the longest)
Run the two lists with separate runners so the cheap part is not queued behind the slow one.
"""
import sys

import numpy as np

# tau_alpha in the preprint convention: (m2, minf, poly); poly ~ m2 where the preprint does not resolve it
MD = {1.0: (0.35, 0.36, 0.34), 0.7: (0.5, 0.52, 0.5), 0.5: (0.75, 0.8, 0.72), 0.4: (1.0, 1.1, 0.95),
      0.3: (1.3, 1.6, 1.2), 0.25: (2.2, 2.5, 1.9), 0.22: (3.0, 3.6, 2.8), 0.2: (4.4, 5.3, 3.8),
      0.18: (7.2, 9.0, 6.2), 0.16: (14, 17, 12), 0.14: (40, 49, 34), 0.13: (110, 120, 95),
      0.12: (355, 282, 320), 0.11: (1830, 1210, 1800), 0.10: (15000, 7800, 18400)}
SWAP = {0.6: (0.5, 0.5, 0.5), 0.4: (0.9, 0.9, 0.9), 0.3: (1.2, 1.3, 1.2), 0.25: (1.7, 1.8, 1.6),
        0.2: (2.8, 3.3, 2.6), 0.17: (4.5, 5.0, 4.2), 0.15: (6.0, 7.0, 5.7), 0.135: (9.0, 10.0, 8.5),
        0.12: (14, 16, 13), 0.11: (20, 22, 20), 0.10: (32, 34, 30), 0.09: (60, 55, 55),
        0.08: (147, 104, 140), 0.075: (300, 160, 300), 0.07: (650, 255, 700), 0.065: (1700, 450, 2000),
        0.06: (4400, 740, 5500)}
MODELS = ("m2", "minf", "poly")
part = sys.argv[1] if len(sys.argv) > 1 else "all"
if part not in ("cheap", "slow", "all"):
    sys.exit(__doc__)


def swap_tau(T, k):
    Ts = np.array(sorted(SWAP)); taus = np.array([SWAP[t][k] for t in Ts])
    return float(np.exp(np.interp(1 / T, 1 / Ts[::-1], np.log(taus[::-1]))))


jobs = []
for mode, table in (("md", MD), ("swap", SWAP)):
    for T, taus in table.items():
        slow = (mode == "md" and T <= 0.11) or (mode == "swap" and T <= 0.065)
        if (part == "cheap" and slow) or (part == "slow" and not slow):
            continue
        for k, m in enumerate(MODELS):
            tau = taus[k]
            ntw, tmax = (20, 20) if tau < 300 else (10, 10) if tau < 1000 else (4, 6)
            ts = swap_tau(T, k)
            teq = max(600.0, (20 if ts <= 300 else 10) * ts)
            seed = 90000 + int(round(T * 1000)) + (5000 if mode == "swap" else 0)
            out = f"runs/dyn_preprint/rho1/{mode}/{m}/T{T:.3f}/s1"
            cost = (ntw - 1 + tmax) * tau + teq
            jobs.append((cost, f"NORESCALE=1 RHO=1 NTW={ntw} TMAX={tmax} scripts/make_dyn.sh {m} 1500 {T:g} {mode} "
                               f"{tau:g} {teq:.0f} {out} {seed}"))
jobs.sort(key=lambda j: -j[0])
fn = f"runs/jobs_angell_preprint_{part}.txt"
with open(fn, "w") as f:
    f.write("\n".join(j for _, j in jobs) + "\n")
tot = sum(c for c, _ in jobs) / 7200.0          # ~7200 tau per core-hour at N = 1500 (measured)
print(f"{len(jobs)} jobs in {fn}, ~{tot:.0f} core-hours; longest: {jobs[0][1]} "
      f"(~{jobs[0][0] / 7200:.0f} h)")
