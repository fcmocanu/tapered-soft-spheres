#!/usr/bin/env python3
"""Model properties of IS ensembles side by side, read from the summary npz files (no recomputation).

  python analysis/properties.py results/rho1_N1500_poly.npz results/rho1_N1500_m2.npz results/rho1_N1500_minf.npz
  python analysis/properties.py results/rho1_N1500_*.npz --out results/properties_N1500.md

In a notebook:  from analysis.properties import properties;  print(properties(files))  (markdown)
                or properties(files, as_dict=True) for the numbers.
Rows: E_IS/N, p, K, G, G/K, p/K, Poisson ratio, moduli.py-convention K', G', G'/K', z, z_eff, delta z,
rattlers, g(x) first peak, near-cutoff contact weight (as in glass_taper/analyze_is.py), c_T, c_L, omega_D, omega_0 (and omega_0/omega_D), saddles excluded ('–' = not checked yet: run
analysis/saddles.py). Errors: standard error over IS;
ratios by bootstrap over IS (ratio of means), as in is_summary.py.
"""
import argparse
import os
import sys

import numpy as np

try:
    from . import figlib as fl
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import figlib as fl  # noqa: E402


def _boot_ratio(a, b, nb=4000, seed=0):
    idx = np.random.default_rng(seed).integers(len(a), size=(nb, len(a)))
    return a.mean() / b.mean(), (a[idx].mean(1) / b[idx].mean(1)).std()


def _sem(v):
    return v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan


def one(path, rho=None):
    """Dict of (value, error) for one summary npz."""
    d = fl.load_minima(path)                      # (quasi-)saddles excluded when known
    R, keys = d["R"], [str(k) for k in d["keys"]]
    c = lambda k: R[:, keys.index(k)]
    out = {}
    for k, name in [("epot", "E_IS/N"), ("p", "p"), ("K", "K"), ("G", "G")]:
        out[name] = (c(k).mean(), _sem(c(k)))
    out["G/K"] = _boot_ratio(c("G"), c("K"))
    out["p/K"] = _boot_ratio(c("p"), c("K"))
    K, G = c("K").mean(), c("G").mean()
    out["Poisson ratio"] = ((3 * K - 2 * G) / (2 * (3 * K + G)), np.nan)
    out["K' (moduli.py)"] = (c("K_alt").mean(), _sem(c("K_alt")))
    out["G' (moduli.py)"] = (c("G_alt").mean(), _sem(c("G_alt")))
    out["G'/K' (moduli.py)"] = _boot_ratio(c("G_alt"), c("K_alt"))
    for k, name in [("z", "z"), ("z_eff", "z_eff"), ("n_rattler", "rattlers per IS")]:
        out[name] = (c(k).mean(), _sem(c(k)))
    out["delta z = z - 6"] = (c("z").mean() - 6, _sem(c("z")))
    if "X" in d.files:
        e = np.linspace(0.4, 1.0, d["X"].shape[1] + 1)
        out["g(x) first peak"] = (0.5 * (e[1:] + e[:-1])[np.argmax(d["X"].sum(0))], np.nan)
        ctr, h = 0.5 * (e[1:] + e[:-1]), d["X"].sum(0)       # analyze_is.py: contacts piling up at the cutoff
        out["weight x in [0.97,1] / [0.90,0.93]"] = (h[(ctr > 0.97) & (ctr < 1.0)].sum()
                                                     / max(h[(ctr > 0.90) & (ctr < 0.93)].sum(), 1), np.nan)
    try:                                           # sound speeds and Debye / phonon frequencies
        en = fl.Ensemble(path, rho=rho)
        out["c_T"], out["c_L"] = (en.cT, np.nan), (en.cL, np.nan)
        out["omega_D"], out["omega_0"] = (en.wD, np.nan), (en.omega0, np.nan)
        out["omega_0/omega_D"] = (en.omega0 / en.wD, np.nan)
        label = fl.plain(en.label)
    except Exception:                              # summaries without modes
        label = str(d["model"]) if "model" in d.files else os.path.basename(path)
    out["saddles excluded"] = (d.n_saddles if d.saddles_known else np.nan, np.nan)
    return label, int(d["N"]), len(R), out


def properties(paths, rho=None, as_dict=False):
    cols = [one(p, rho) for p in paths]
    if as_dict:
        return {f"{lab} N={N}": out for lab, N, n, out in cols}
    rows = list(dict.fromkeys(k for *_, out in cols for k in out))
    L = ["| quantity | " + " | ".join(f"{lab} (N = {N}, {n} IS)" for lab, N, n, _ in cols) + " |",
         "|---|" + "---|" * len(cols)]
    for r in rows:
        cells = []
        for *_, out in cols:
            v, e = out.get(r, (np.nan, np.nan))
            if r == "saddles excluded":
                cells.append("not checked" if not np.isfinite(v) else f"{int(v)}")
                continue
            cells.append("–" if not np.isfinite(v) else (f"{v:.4f}" if not np.isfinite(e) else f"{v:.4f} ± {e:.4f}"))
        L.append(f"| {r} | " + " | ".join(cells) + " |")
    return "\n".join(L)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("npz", nargs="+")
    ap.add_argument("--rho", type=float, default=None)
    ap.add_argument("--out", default=None, help="also write the table to this .md file")
    a = ap.parse_args()
    t = properties(a.npz, a.rho)
    print(t)
    if a.out:
        open(a.out, "w").write(t + "\n")
