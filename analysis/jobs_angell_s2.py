#!/usr/bin/env python3
# s2 for every Angell state with only s1: start from s1/s_final.data (-> s2/s_eq.data, resume), TAU_EST = measured tau,
# TEQ 0, new seed, same env/NTW/TMAX as the s1 job line. Usage: jobs_angell_s2.py TABLE JOBS_IN JOBS_OUT [--dry-run]
import os, re, shutil, sys
table, jobs_in, jobs_out = sys.argv[1:4]; dry = "--dry-run" in sys.argv; R = "runs/dyn_preprint/rho1"; taus = {}
for l in open(table):
    f = l.split()
    if len(f) == 9 and f[3] in ("md", "swap") and f[7] == "1": taus[(f[3], f[0], f[2])] = float(f[4])
lines = open(jobs_in).read().splitlines(); jobs = []
for (mode, model, T), tau in sorted(taus.items(), key=lambda kv: -kv[1]):
    d = f"{R}/{mode}/{model}/T{T}"
    if os.path.exists(f"{d}/s2"): continue
    src = [l for l in lines if re.search(rf"{re.escape(d)}/s1(\s|$)", l)]; fin = f"{d}/s1/s_final.data"
    if len(src) != 1 or not os.path.isfile(fin): sys.exit(f"!! {d}: {len(src)} job lines, s_final {os.path.isfile(fin)}; nothing written")
    tok = src[0].split(); i = next(k for k, t in enumerate(tok) if t.endswith("make_dyn.sh"))
    a = tok[i+1:i+9]; a[4] = f"{tau:.4g}"; a[5] = "0"; a[6] = f"{d}/s2"; a[7] = str(int(a[7]) + 2000)
    jobs.append((" ".join(tok[:i+1] + a + tok[i+9:]), fin, f"{d}/s2")); print(f"{mode:4s} {model:4s} T={T} tau={tau:10.3f}")
if dry: print("\n".join(j[0] for j in jobs)); sys.exit()
for _, fin, s2 in jobs: os.makedirs(s2, exist_ok=True); shutil.copy(fin, f"{s2}/s_eq.data")
open(jobs_out, "w").write("\n".join(j[0] for j in jobs) + "\n"); print(f"wrote {jobs_out} ({len(jobs)} jobs)")
