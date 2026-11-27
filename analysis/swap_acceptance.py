#!/usr/bin/env python3
"""Swap acceptance rate per model and temperature, read from the LAMMPS logs (no new runs).

Every stage run with `fix swap/poly` prints the cumulative attempts f_sw[1] and accepted swaps
f_sw[2] in its thermo block. For each such block the acceptance is
(accepted_last - accepted_first) / (attempts_last - attempts_first). Blocks are kept when their
mean kinetic temperature is within 10 % of the state's T (this drops the melt at T = 1).
Logs searched: log.dyn / log.prod (dynamics: swap equilibration of every MD and swap state,
plus swap production) and log.sample_* (IS parents at T_p).

Usage
  python analysis/swap_acceptance.py runs/dyn runs/rho1.0            # all logs below these folders
  python analysis/swap_acceptance.py runs/dyn --out results/swap_acceptance.md
In a notebook: from analysis.swap_acceptance import acceptance_table; rows = acceptance_table(["runs/dyn"])
Model and T come from the path (.../<model>/T<T>/..., .../Tp<T>/<model>/..., <model>_T<T>).
"""
import argparse
import os
import re
from collections import defaultdict

import numpy as np

MODELS = ("poly", "minf", "m2")


def blocks(path):
    """(mean T, attempts, accepted) for every thermo block that has f_sw columns."""
    out, cur = [], None
    with open(path, errors="replace") as f:
        for line in f:
            s = line.split()
            if s[:1] == ["Step"] and "f_sw[1]" in s:
                cur = dict(iT=s.index("Temp"), ia=s.index("f_sw[1]"), ik=s.index("f_sw[2]"), rows=[])
                continue
            if cur is None:
                continue
            if line.startswith("Loop time") or not s or not s[0].lstrip("-").isdigit():
                if cur["rows"]:
                    r = np.array(cur["rows"])
                    if r[-1, 1] > r[0, 1]:
                        out.append((r[:, 0].mean(), r[-1, 1] - r[0, 1], r[-1, 2] - r[0, 2]))
                cur = None
                continue
            try:
                cur["rows"].append([float(s[cur["iT"]]), float(s[cur["ia"]]), float(s[cur["ik"]])])
            except (ValueError, IndexError):
                pass
    return out


def state_of(path):
    parts = path.replace("\\", "/").split("/")
    model = next((p for p in reversed(parts) for m in MODELS if p == m or p.startswith(m + "_")), None)
    model = next((m for m in MODELS if model and (model == m or model.startswith(m + "_"))), None)
    T = None
    for p in reversed(parts):
        m = re.search(r"(?:^|_)Tp?([0-9]*\.?[0-9]+)$", p)
        if m:
            T = float(m.group(1)); break
    kind = "dyn/" + next((p for p in parts if p in ("md", "swap")), "?") if "dyn" in parts else "IS parents"
    return model, T, kind


def acceptance_table(roots):
    acc = defaultdict(lambda: [0.0, 0.0, 0])
    for root in roots:
        for d, _, files in os.walk(root):
            for fn in files:
                if not (fn in ("log.dyn", "log.prod") or fn.startswith("log.sample")):
                    continue
                p = os.path.join(d, fn)
                model, T, kind = state_of(p)
                if model is None or T is None:
                    continue
                for Tm, na, nk in blocks(p):
                    if abs(Tm - T) <= 0.1 * T:
                        a = acc[(model, T, kind)]
                        a[0] += na; a[1] += nk; a[2] += 1
    return sorted([dict(model=m, T=T, source=k, attempts=int(v[0]), acceptance=v[1] / v[0], blocks=v[2])
                   for (m, T, k), v in acc.items()], key=lambda r: (r["T"], r["model"], r["source"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows = acceptance_table(a.roots)
    Ts = sorted({r["T"] for r in rows}, reverse=True)
    ms = [m for m in ("poly", "m2", "minf") if any(r["model"] == m for r in rows)]
    L = ["Swap acceptance (accepted / attempted diameter exchanges), all swap stages at each T", "",
         "| T | " + " | ".join(ms) + " | m∞ / m2 |", "|---|" + "---|" * (len(ms) + 1)]
    for T in Ts:
        v = {}
        for m in ms:
            sel = [r for r in rows if r["T"] == T and r["model"] == m]
            if sel:
                v[m] = sum(r["acceptance"] * r["attempts"] for r in sel) / sum(r["attempts"] for r in sel)
        ratio = f"{v['minf'] / v['m2']:.2f}" if "minf" in v and "m2" in v and v["m2"] > 0 else ""
        L.append(f"| {T:g} | " + " | ".join(f"{100 * v[m]:.2f} %" if m in v else "" for m in ms) + f" | {ratio} |")
    L += ["", "| model | T | source | attempts | acceptance | blocks |", "|---|---|---|---|---|---|"]
    L += [f"| {r['model']} | {r['T']:g} | {r['source']} | {r['attempts']:.3g} | {100 * r['acceptance']:.2f} % | {r['blocks']} |"
          for r in rows]
    t = "\n".join(L)
    print(t)
    if a.out:
        open(a.out, "w").write(t + "\n")
