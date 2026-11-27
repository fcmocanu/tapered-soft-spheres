#!/usr/bin/env python3
"""Job lines for MD state points with the Fig. 4 protocol, so that a density can be walked down in temperature in
rounds (each round's run lengths from the tau_alpha measured in the rounds before):

  random start, melt at T = 1 with swap (50 tau), swap equilibration at T for TEQ = max(3000 tau, 20 swap tau_alpha);
  a first MD run (<first-root>/rho<RHO>/md/<model>/T<T>/s<k>) of 14 TAU_EST (NTW 5, TMAX 10; 10 TAU_EST with NTW 2,
  TMAX 9 where TAU_EST > 10^4), then a continuation from its last frame with the same settings
  (<root>/rho<RHO>/md/<model>/T<T>/s<k>), which is the one measured (analysis/md_table.py); RUNS runs per state.

TAU_EST: from --tau-table (a Fig. 4 table, e.g. md_table.py output): the state's own tau if measured, else log tau
interpolated linearly in 1/T between the model's two nearest measured states, or extrapolated from them and
multiplied by --pad (default 1.5: the first run must be >= 10 tau_alpha). --fit quad extrapolates log tau with a
parabola in 1/T through the three nearest measured states instead (log tau grows faster than linearly in 1/T, so a
straight line underestimates several steps below the data). --tau MODEL:T:TAU overrides.
A run whose continuation is finished (DONE) is skipped; the drivers are restart-safe, so a list can be rerun.
Seeds depend only on (model, T, k): the same run always gets the same seed.

For a cluster with a wall-time limit (CSD3: 12 h), --split PREFIX writes two lists instead of stdout: PREFIX_A.txt
(swap equilibration and first run, with the continuation in the same line when the line fits in --max-hours) and
PREFIX_B.txt (the other continuations, to run after A), as for Fig. 4. Lines over --max-hours are flagged with "!!".

--piece-hours H: every run makes its production in restartable pieces of about H hours (make_dyn.sh SEG_TAU), so a
line can be longer than the wall time: resubmitting the list continues each run from its last checkpoint, and a job
that ends mid-line loses at most one piece per run. The frames, and so the analysis, are those of an uncut run.

--states MODEL:T ... gives the states one by one instead of every model at every --T.

Usage (repo root; lines to stdout, a cost estimate to stderr):
  python scripts/jobs_md_ladder.py --rho 1.2 --T 1.0 0.8 0.6 --tau-table figures/rho12_md.txt > runs/jobs_X.txt
  scripts/run_jobs.sh runs/jobs_X.txt 11
  python scripts/jobs_md_ladder.py --rho 1.2 --T 0.29 0.28 --models m2 --tau-table runs/rho12_md.txt --fit quad \
      --split runs/jobs_X --rate 17500 --eq-hours 0.86      (CSD3: then sbatch A, and B after A)
  python scripts/jobs_md_ladder.py --rho 1.2 --states m2:0.275 --tau-table runs/rho12_md.txt --fit quad \
      --piece-hours 1 --rate 17500 --eq-hours 0.86 --order long > runs/jobs_X.txt   (CSD3: sbatch it, resubmit)
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "analysis"))

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--rho", type=float, required=True)
ap.add_argument("--T", type=float, nargs="+", default=[])
ap.add_argument("--models", nargs="+", default=["poly", "m2", "minf"])
ap.add_argument("--states", nargs="+", default=[], metavar="MODEL:T", help="instead of --models x --T, e.g. m2:0.28")
ap.add_argument("--tau-table", default=None)
ap.add_argument("--tau", nargs="*", default=[], metavar="MODEL:T:TAU")
ap.add_argument("--pad", type=float, default=1.5)
ap.add_argument("--fit", choices=["linear", "quad"], default="linear", help="extrapolation of log tau in 1/T")
ap.add_argument("--runs", type=int, default=16)
ap.add_argument("--N", type=int, default=1500)
ap.add_argument("--teq", type=float, default=3000.0, help="swap equilibration, >= 20 swap tau_alpha at every T used")
ap.add_argument("--root", default="runs/dyn_preprint")
ap.add_argument("--first-root", default="runs/dyn_preprint_first")
ap.add_argument("--env", default="NORESCALE=1", help="environment for every line besides RHO, DT, NTW, TMAX")
ap.add_argument("--dt", type=float, default=None, help="default 0.01 at rho <= 1, 0.006 above")
ap.add_argument("--seed0", type=int, default=820000)
ap.add_argument("--order", choices=["T", "long"], default="T", help="T: highest T first; long: longest first")
ap.add_argument("--rate", type=float, default=9000.0, help="estimate only: MD tau per job-hour")
ap.add_argument("--eq-hours", type=float, default=1.2, help="estimate only: hours per swap equilibration")
ap.add_argument("--split", default=None, metavar="PREFIX", help="write PREFIX_A.txt and PREFIX_B.txt (see above)")
ap.add_argument("--max-hours", type=float, default=8.0, help="--split: longest line by the estimate")
ap.add_argument("--piece-hours", type=float, default=0, help="restartable pieces of this length where a run is longer")
a = ap.parse_args()

dt = a.dt or (0.01 if a.rho <= 1.0 + 1e-9 else 0.006)
meas = {}
if a.tau_table:
    from angell_lines import read_table
    for r in read_table(a.tau_table):
        if r[3] == "md" and abs(r[1] - a.rho) < 1e-6:
            meas[(r[0], round(r[2], 4))] = r[4]
over = {(m, round(float(t), 4)): float(v) for m, t, v in (s.split(":") for s in a.tau)}


def estimate(m, T):
    if (m, round(T, 4)) in over:
        return over[(m, round(T, 4))], "given"
    if (m, round(T, 4)) in meas:
        return meas[(m, round(T, 4))], "measured"
    pts = sorted((1 / t, np.log(v)) for (mm, t), v in meas.items() if mm == m)
    if len(pts) < 2:
        sys.exit(f"no tau for {m} T = {T}: give --tau {m}:{T}:TAU or measure two states first")
    x = np.array([p[0] for p in pts]); y = np.array([p[1] for p in pts])
    inside = x.min() <= 1 / T <= x.max()
    deg = 2 if a.fit == "quad" and not inside and len(pts) >= 3 else 1
    k = np.sort(np.argsort(np.abs(x - 1 / T))[:deg + 1])
    v = float(np.exp(np.polyval(np.polyfit(x[k], y[k], deg), 1 / T)))
    how = "linear" if deg == 1 else "quad"
    return (v, "interpolated") if inside else (v * a.pad, f"extrapolated {how} x {a.pad:g}")


jobs, plan, jb = [], [], []
MODELS = ["poly", "m2", "minf"]                      # fixed order: the seed of a run does not depend on the command
states = ([(m, float(t)) for m, t in (x.split(":") for x in a.states)] if a.states
          else [(m, T) for m in a.models for T in a.T])
if not states:
    sys.exit("give --T (with --models) or --states")
for m, T in states:
    im = MODELS.index(m)
    te, how = estimate(m, T)
    grid, nt = (("NTW=2", "TMAX=9"), 10) if te > 1e4 else (("NTW=5", "TMAX=10"), 14)
    seg = a.piece_hours > 0
    env = " ".join([f"RHO={a.rho:g}", a.env, f"DT={dt:g}", *grid, *([f"SEG_TAU={a.piece_hours * a.rate:.0f}"] if seg
                                                                    else [])]).strip()
    todo = 0
    for k in range(1, a.runs + 1):
        d1 = f"{a.first_root}/rho{a.rho:g}/md/{m}/T{T:.3f}/s{k}"
        d2 = f"{a.root}/rho{a.rho:g}/md/{m}/T{T:.3f}/s{k}"
        if os.path.isfile(f"{d2}/DONE"):
            continue
        seed = a.seed0 + 100 * round(1000 * T) + 40 * im + 2 * k
        first = f"{env} scripts/make_dyn.sh {m} {a.N} {T:g} md {te:.4g} {a.teq:g} {d1} {seed}"
        cont = (f"mkdir -p {d2} && {{ [ -f {d2}/s_eq.data ] || cp {d1}/s_final.data {d2}/s_eq.data; }} && "
                f"{env} scripts/make_dyn.sh {m} {a.N} {T:g} md {te:.4g} 0 {d2} {seed + 1}")
        h1 = 0 if os.path.isfile(f"{d1}/DONE") else a.eq_hours + nt * te / a.rate
        h2 = nt * te / a.rate
        if a.split and h1 + h2 > a.max_hours:
            if h1:
                jobs.append((T, h1, first, seg))
            jb.append((T, h2, cont, seg))
        else:
            jobs.append((T, h1 + h2, first + " && " + cont, seg))
        todo += 1
    h1 = (0 if all(os.path.isfile(f"{a.first_root}/rho{a.rho:g}/md/{m}/T{T:.3f}/s{k}/DONE")
                   for k in range(1, a.runs + 1)) else a.eq_hours + nt * te / a.rate)
    plan.append((m, T, te, how, todo, h1, nt * te / a.rate))
key = (lambda j: (-j[0], -j[1])) if a.order == "T" else (lambda j: -j[1])
jobs.sort(key=key); jb.sort(key=key)
for m, T, te, how, n, h1, h2 in plan:
    print(f"{m:5s} T {T:6.3f}: TAU_EST {te:9.4g} ({how}), {n:2d} runs to do, first {h1:4.1f} h + continuation "
          f"{h2:4.1f} h per run", file=sys.stderr)
lists = [("A", jobs), ("B", jb)] if a.split else [("", jobs)]
for lab, j in lists:
    if a.split:
        f = f"{a.split}_{lab}.txt"
        if os.path.exists(f):
            sys.exit(f"!! {f} exists; nothing written")
    tot = sum(x[1] for x in j)
    print(f"{'list ' + lab + ': ' if lab else ''}{len(j)} jobs, ~{tot:.0f} job-hours (estimate: {a.eq_hours:g} h per "
          f"equilibration, {a.rate:g} MD tau per job-hour), longest ~{max([x[1] for x in j] or [0]):.1f} h",
          file=sys.stderr)
if a.split:
    for lab, j in lists:
        with open(f"{a.split}_{lab}.txt", "w") as fh:
            fh.write("".join(x[2] + "\n" for x in j))
    print(f"{len(jobs)} jobs in {a.split}_A.txt + {len(jb)} in {a.split}_B.txt", file=sys.stderr)
else:
    print("\n".join(x[2] for x in jobs))
over = [x for _, j in lists for x in j if x[1] > a.max_hours and not x[3]] if a.split or a.piece_hours else []
if over:
    print(f"!! {len(over)} lines longer than {a.max_hours:g} h by the estimate (longest {max(x[1] for x in over):.1f} h)",
          file=sys.stderr)
