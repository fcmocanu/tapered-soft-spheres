#!/usr/bin/env python3
"""Fig. 8 decision: where does L-BFGS land relative to the preprint's two classes of minimisers?

The preprint's Fig. 8 finds F_> insensitive to the minimiser, and two classes in the ultralocal part F_<:
CG and "LBFGS" (actually LAMMPS's HFTN) give substantially more rattler-like modes than FIRE and SD.
Rule (Felix, 29 Sep): if a genuine L-BFGS lands with CG/HFTN (closer to them than to FIRE/SD), the preprint's
argument stands and L-BFGS replaces HFTN in the figure; otherwise show all five.

Reported per minimiser (the runs are paired: same parents, same velocities and thermostat seed, same 100 MD steps):
  - rattler-like modes per IS: all F_< modes, and those below omega_0, at the preprint's eps = 2e-3 and at eps = 1;
  - F_> at omega/omega_D = 0.03, 0.05, 0.08, 0.12 (bootstrap over parents), to check the "insensitive" claim;
  - mean E_IS/N; and, for L-BFGS, the fraction of parents where it reaches the same minimum as each other minimiser.
Verdict: class means C = mean(CG, HFTN) and F = mean(FIRE, SD) of the rattler-like count; L-BFGS belongs to the
CG/HFTN class if |L - C| < |L - F|, provided the classes are separated (|C - F| > 2 sigma); F_> must agree within
2 sigma across all minimisers for the "insensitive" statement.

Usage: python analysis/compare_minimisers.py results/preprint_min_{fire,cg,sd,hftn,lbfgs}_minf.npz [--rho 1.0]
"""
import argparse
import os
import re
import sys

import numpy as np

try:
    from . import figlib as fl
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import figlib as fl  # noqa: E402

XG = np.array([0.03, 0.05, 0.08, 0.12])


def name_of(path):
    m = re.search(r"min_([a-z]+)_", os.path.basename(path))
    return m.group(1) if m else os.path.basename(path)


def rattler_counts(e, eps, below_w0=False):
    """Ultralocal (F_<) modes per IS, optionally only below omega_0."""
    return np.array([((y <= eps) & ((w < e.w0) if below_w0 else True)).sum() for w, y in zip(e.W, e.Y)], float)


def mean_err(v):
    return v.mean(), v.std(ddof=1) / np.sqrt(len(v))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("npz", nargs="+")
    ap.add_argument("--rho", type=float, default=1.0)
    a = ap.parse_args()
    ens, E = {}, {}
    for p in a.npz:
        k = name_of(p)
        ens[k] = fl.Ensemble(p, rho=a.rho)
        d = np.load(p, allow_pickle=True)
        keys = [str(x) for x in d["keys"]]
        E[k] = dict(zip([os.path.basename(str(f)) for f in d["files"]], d["R"][:, keys.index("epot")]))
    names = [m for m in ("fire", "sd", "cg", "hftn", "lbfgs") if m in ens] + [m for m in ens if m not in
                                                                              ("fire", "sd", "cg", "hftn", "lbfgs")]
    print(f"{'minimiser':10s} {'n_IS':>5s} {'E_IS/N':>9s} " + " ".join(f"{h:>18s}" for h in
          ("F_< /IS eps=2e-3", "F_< <w0 eps=2e-3", "F_< /IS eps=1")))
    R = {}
    for m in names:
        e = ens[m]
        cols = [mean_err(rattler_counts(e, 2e-3)), mean_err(rattler_counts(e, 2e-3, True)), mean_err(rattler_counts(e, 1.0))]
        R[m] = cols
        print(f"{m:10s} {e.n:5d} {np.mean(list(E[m].values())):9.5f} " +
              " ".join(f"{v:9.3f} ± {s:6.3f}" for v, s in cols))
    # F_> across minimisers
    F = {m: ens[m].cumulative(XG, 1.0, "gt", nboot=400) for m in names}
    ref = np.mean([F[m][0] for m in names], 0)
    print("\nF_> at w/wD " + ", ".join(f"{x:.2f}" for x in XG) + "  (deviation from the mean over minimisers, in sigma)")
    worst = 0.0
    for m in names:
        Fm, lo, hi = F[m]
        w = (hi - lo) / 2
        z = np.where(w > 0, (Fm - ref) / np.where(w > 0, w, 1), 0.0)   # no modes there: no test
        worst = max(worst, np.abs(z).max())
        print(f"  {m:8s} " + ", ".join(f"{f:.2e} ({zz:+.1f})" for f, zz in zip(Fm, z)))
    print(f"  -> F_> {'insensitive to the minimiser (all within 2 sigma)' if worst <= 2 else 'differs between minimisers (max %.1f sigma)' % worst}")
    if "lbfgs" in E:
        print("\nL-BFGS reaches the same minimum as: " + ", ".join(
            f"{m} {100 * np.mean([abs(E['lbfgs'][f] - E[m][f]) < 1e-7 for f in set(E['lbfgs']) & set(E[m])]):.0f} %"
            for m in names if m != "lbfgs"))
    need = {"fire", "sd", "cg", "hftn", "lbfgs"}
    if need <= set(R):
        print("\nClasses (rattler-like modes per IS):")
        verdicts = []
        for j, lab in enumerate(("all F_<, eps = 2e-3 (preprint)", "F_< below w0, eps = 2e-3", "all F_<, eps = 1")):
            C = np.mean([R["cg"][j][0], R["hftn"][j][0]]); Fm = np.mean([R["fire"][j][0], R["sd"][j][0]])
            sep_err = 0.5 * np.sqrt(sum(R[m][j][1] ** 2 for m in ("cg", "hftn", "fire", "sd")))
            L = R["lbfgs"][j][0]
            separated = abs(C - Fm) > 2 * sep_err
            cls = "CG/HFTN" if abs(L - C) < abs(L - Fm) else "FIRE/SD"
            verdicts.append((separated, cls))
            print(f"  {lab:30s}: CG/HFTN {C:.3f}, FIRE/SD {Fm:.3f} ({'separated' if separated else 'NOT separated'}), "
                  f"L-BFGS {L:.3f} -> {cls} class")
        sep, cls = verdicts[0]
        if not sep:
            print("\nFig. 8: the two classes are not separated in these data at the preprint's eps; show all five and "
                  "revise the text's two-class statement.")
        elif cls == "CG/HFTN":
            print("\nFig. 8: L-BFGS lands with CG/HFTN -> the preprint's argument stands; show L-BFGS in place of HFTN.")
        else:
            print("\nFig. 8: L-BFGS lands with FIRE/SD -> show all five minimisers and revise the text.")
