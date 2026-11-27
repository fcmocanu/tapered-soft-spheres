#!/usr/bin/env python3
# Continuation runs for the preprint Angell set: s2 starts from s1/s_final.data (-> s2/s_eq.data, resume 1),
# TAU_EST = measured tau_alpha, NTW = 5, TMAX = 6 (10 tau run, lags to 6 tau). Call copied from the s1 job line.
# Further windows: --from s2 --sample s3 [--only md:m2:0.100 ...] [--tau md:m2:0.100=20000 ...]; the seed is the
# s1 seed + 1000 * (sample number - 1), as before for s2, so every window gets its own seed.
import argparse, os, re, shutil, sys
ROOT = "runs/dyn_preprint/rho1"
STATES = [("md","m2","0.100",18263.6),("md","poly","0.100",19299.8),("md","minf","0.100",9018.5),
  ("swap","m2","0.060",4584.3),("swap","poly","0.060",4392.8),
  ("md","m2","0.110",3094.1),("md","poly","0.110",2107.3),("md","minf","0.110",1755.0),
  ("md","minf","0.120",517.1),("md","m2","0.120",433.9),("md","poly","0.120",401.7)]
ap = argparse.ArgumentParser()
ap.add_argument("--jobs-in", default="runs/jobs_angell_preprint.txt")
ap.add_argument("--jobs-out", default="runs/jobs_angell_cont.txt")
ap.add_argument("--sample", default="s2"); ap.add_argument("--from", dest="src", default="s1")
ap.add_argument("--only", nargs="*", default=[]); ap.add_argument("--tau", nargs="*", default=[])
ap.add_argument("--ntw", type=int, default=5)
ap.add_argument("--tmax", type=float, default=6); ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()
lines = open(a.jobs_in).read().splitlines(); jobs, todo = [], []
tau_over = {k: float(v) for k, v in (t.split("=") for t in a.tau)}
for mode, model, T, tau in STATES:
    key = f"{mode}:{model}:{T}"
    if a.only and key not in a.only: continue
    tau = tau_over.get(key, tau)
    d = f"{ROOT}/{mode}/{model}/T{T}"; s1, s2 = f"{d}/s1", f"{d}/{a.sample}"
    src = [l for l in lines if re.search(rf"{re.escape(s1)}(\s|$)", l)]
    if len(src) != 1: sys.exit(f"!! {s1}: {len(src)} matching lines in {a.jobs_in}")
    fin = f"{d}/{a.src}/s_final.data"
    if not os.path.isfile(fin) or "Velocities" not in open(fin).read(): sys.exit(f"!! {fin}: missing or no Velocities")
    tok = src[0].split(); i = next(k for k, t in enumerate(tok) if t.endswith("make_dyn.sh"))
    args = tok[i+1:i+9]; args[4] = f"{tau:.1f}"; args[5] = "0"; args[6] = s2; args[7] = str(int(args[7]) + 1000 * (int(a.sample.lstrip("s")) - 1))
    pre = [t for t in tok[:i] if not re.match(r"(NTW|TMAX)=", t)]
    jobs.append(" ".join(pre + [f"NTW={a.ntw}", f"TMAX={a.tmax:g}", tok[i]] + args + tok[i+9:])); todo.append((fin, s2))
    print(f"{mode:4s} {model:4s} T={T} tau={tau:8.1f} run={(a.ntw-1+a.tmax)*tau:9.0f}")
if a.dry_run: print("\n".join(jobs)); sys.exit()
for fin, s2 in todo: os.makedirs(s2, exist_ok=True); shutil.copy(fin, f"{s2}/s_eq.data")
open(a.jobs_out, "w").write("\n".join(jobs) + "\n"); print(f"wrote {a.jobs_out} ({len(jobs)} jobs)")
