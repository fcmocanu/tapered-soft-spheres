#!/usr/bin/env python3
# Independent extra samples (fresh start) for given Angell states. Every window reaches a full F_s decay (Felix,
# 10 Oct): TAU_EST = the largest tau_alpha among the state's finished samples (the table's mean if none), NTW = 5,
# TMAX = 10 (lags to 10 TAU_EST, a 14 TAU_EST run). TEQ: s1's, and for swap states at least 20 TAU_EST (the poly
# T = 0.060 swap chain kept ageing for ~16 tau after a 10 tau TEQ).
# Usage: jobs_angell_fresh.py TABLE JOBS_IN JOBS_OUT s4,s5 mode:model:T ...
import glob, os, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figlib as fl  # noqa: E402
table, jobs_in, jobs_out, samples = sys.argv[1:5]; states = sys.argv[5:]; R = "runs/dyn_preprint/rho1"; tau = {}
for l in open(table):
    f = l.split()
    if len(f) == 9 and f[3] in ("md", "swap"): tau[f"{f[3]}:{f[0]}:{f[2]}"] = float(f[4])


def tau_max(d, fallback):            # largest tau_alpha among the state's finished samples
    t = [fl._tau_alpha(*np.loadtxt(f)[:, :2].T) for f in glob.glob(f"{d}/s*/s.fs.av")]
    t = [v for v in t if np.isfinite(v)]
    return max(t) if t else fallback


lines = open(jobs_in).read().splitlines(); jobs = []
for st in sorted(states, key=lambda s: -tau[s]):
    mode, model, T = st.split(":"); d = f"{R}/{mode}/{model}/T{T}"
    src = [l for l in lines if re.search(rf"{re.escape(d)}/s1(\s|$)", l)]
    if len(src) != 1: sys.exit(f"!! {d}: {len(src)} job lines; nothing written")
    tok = src[0].split(); i = next(k for k, t in enumerate(tok) if t.endswith("make_dyn.sh"))
    pre = [t for t in tok[:i] if not re.match(r"(NTW|TMAX)=", t)]
    te = tau_max(d, tau[st])
    for s in samples.split(","):
        if os.path.exists(f"{d}/{s}"): sys.exit(f"!! {d}/{s} exists; nothing written")
        a = tok[i+1:i+9]; a[4] = f"{te:.4g}"; a[6] = f"{d}/{s}"; a[7] = str(int(a[7]) + 1000 * int(s.lstrip("s")))
        if mode == "swap": a[5] = f"{max(float(a[5]), 20 * te):.0f}"
        jobs.append(" ".join(pre + ["NTW=5", "TMAX=10", tok[i]] + a + tok[i+9:]))
    print(f"{st:18s} tau={tau[st]:9.1f} tau_est={te:9.1f} teq={a[5]} run={14 * te:.0f}")
open(jobs_out, "w").write("\n".join(jobs) + "\n"); print(f"wrote {jobs_out} ({len(jobs)} jobs)")
