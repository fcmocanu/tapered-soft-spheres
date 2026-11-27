#!/usr/bin/env python3
"""One more continuation window for every swap state of the preprint-convention Angell set (Fig. 4).

For each swap state in TABLE the script follows the continuation chain s1 -> s2 -> ... (a window counts as a
continuation when its s_eq.data is byte-identical to the previous window's s_final.data, so fresh samples such as
s4/s5 are not mistaken for chain links). The new window starts from the chain end's s_final.data and goes in the
first free sample slot. It has TAU_EST = the table's mean tau, TEQ 0, NTW 5 and TMAX 6, which gives a 10 tau_alpha
run, the same protocol as jobs_angell_cont.py. The make_dyn.sh call is copied from the state's s1 job line, so the
model, N, rho and convention stay identical. The seed is the s1 seed + 1000 * sample number.

  python3 analysis/jobs_angell_swap_pass.py figures/fig04_s45.txt --dry-run   # show chains and jobs only
  python3 analysis/jobs_angell_swap_pass.py figures/fig04_s45.txt             # write runs/jobs_angell_swap_pass.txt
Options: --jobs-in (default runs/jobs_angell_preprint_all.txt), --jobs-out, --only swap:m2:0.060 ...
"""
import argparse, filecmp, os, re, shutil, sys

ROOT = "runs/dyn_preprint/rho1"
ap = argparse.ArgumentParser()
ap.add_argument("table")
ap.add_argument("--jobs-in", default="runs/jobs_angell_preprint_all.txt")
ap.add_argument("--jobs-out", default="runs/jobs_angell_swap_pass.txt")
ap.add_argument("--only", nargs="*", default=[])
ap.add_argument("--ntw", type=int, default=5)
ap.add_argument("--tmax", type=float, default=6)
ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()

tau = {}
for l in open(a.table):
    f = l.split()
    if len(f) == 9 and f[3] == "swap":
        tau[(f[0], f[2])] = float(f[4])
lines = open(a.jobs_in).read().splitlines()


def chain(d):
    """Continuation chain s1, s2, ... of state dir d, and the first free sample number."""
    ks = sorted(int(m.group(1)) for n in os.listdir(d) if (m := re.fullmatch(r"s(\d+)", n)))
    ch = ["s1"]
    for k in ks[1:]:
        prev, cur = f"{d}/{ch[-1]}/s_final.data", f"{d}/s{k}/s_eq.data"
        if os.path.isfile(prev) and os.path.isfile(cur) and filecmp.cmp(prev, cur, shallow=False):
            ch.append(f"s{k}")
    return ch, max(ks) + 1


out, todo, bad = [], [], 0
for (model, T), t in sorted(tau.items(), key=lambda kv: -kv[1]):  # longest first
    if a.only and f"swap:{model}:{T}" not in a.only:
        continue
    d = f"{ROOT}/swap/{model}/T{T}"
    if not os.path.isdir(f"{d}/s1"):
        print(f"!! {d}/s1 missing"); bad += 1; continue
    ch, k = chain(d)
    fin, new = f"{d}/{ch[-1]}/s_final.data", f"{d}/s{k}"
    if not os.path.isfile(fin) or "Velocities" not in open(fin).read():
        print(f"!! {fin} missing or has no Velocities section (window still running?)"); bad += 1; continue
    src = [l for l in lines if re.search(rf"{re.escape(d)}/s1(\s|$)", l)]
    if len(src) != 1:
        print(f"!! {d}/s1: {len(src)} matching lines in {a.jobs_in}"); bad += 1; continue
    tok = src[0].split()
    i = next(j for j, x in enumerate(tok) if x.endswith("make_dyn.sh"))
    # make_dyn.sh MODEL N T MODE TAU_EST TEQ OUTDIR SEED
    args = tok[i + 1:i + 9]
    args[4] = f"{t:.4g}"; args[5] = "0"; args[6] = new; args[7] = str(int(args[7]) + 1000 * k)
    pre = [x for x in tok[:i] if not re.match(r"(NTW|TMAX)=", x)]
    out.append(" ".join(pre + [f"NTW={a.ntw}", f"TMAX={a.tmax:g}", tok[i]] + args + tok[i + 9:]))
    todo.append((fin, new))
    print(f"{model:4s} T={T}  tau={t:8.1f}  chain {'>'.join(ch)} -> s{k}  run={(a.ntw - 1 + a.tmax) * t:8.0f}")

if bad:
    sys.exit(f"{bad} state(s) not set up; nothing written")
print(f"total run time {sum((a.ntw - 1 + a.tmax) * t for (m, T), t in tau.items() if not a.only or f'swap:{m}:{T}' in a.only):.0f} (time units)")
if a.dry_run:
    print("\n".join(out))
else:
    for fin, new in todo:
        os.makedirs(new)
        shutil.copy(fin, f"{new}/s_eq.data")
    open(a.jobs_out, "w").write("\n".join(out) + "\n")
    print(f"wrote {a.jobs_out} ({len(out)} jobs)")
