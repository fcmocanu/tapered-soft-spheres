#!/usr/bin/env python3
"""Thread 2 check: does a reproduced ensemble agree with the preprint's original one within the
bootstrap errors over parents?

Each PAIR is  ours.npz=orig.npz[|label]  (is_summary.py output for ours; tools/make_npz.py wraps the
original spectra). Both are read in LJ units (the preprint's axes). For each pair it prints a markdown
block with, for every quantity, ours, original, the difference and z = difference / combined error
(errors: bootstrap over parents, each ensemble resampled independently):
  - E_IS/N mean and median (when both files carry energies)
  - f_<, the fraction of ultralocal modes (PR*N - 1 <= eps)
  - log10 F, F_>, F_< at the grid frequencies (only where both have >= --min-modes modes below omega,
    and below both spectra's highest computed frequency)
  - the draft exponent beta (slope of the cumulative F_> - 1) with the upper end at f * omega_0,
    omega_0 taken from OUR moduli for both, so the two use the same window
and a one-line verdict: agree if every |z| < --zmax, otherwise the quantities that fail.

Usage
  compare_original.py "results/preprint_N1500q_m2.npz=results/orig_N1500q_m2.npz|Figs. 5-7, m = 2" ... \\
      [--eps 2e-3] [--grid 0.03 0.1 0.3 1] [--fracs 1 0.7 0.5] [--zmax 3] [--nboot 400]
Overlay figure of the same pair (the eye check):
  plot_modes.py figures/cmp.png "ours.npz|ours" "orig.npz|original|dashed" --lj --eps 2e-3 --panels F,Fgt,Flt
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figlib as fl  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("pairs", nargs="+")
ap.add_argument("--eps", default="2e-3", help="PR*N - 1 threshold (preprint: 2e-3; ours: 1), <c>floor = c times the momentum floor of the pair's N, or floor+<d> (figlib.eps_value)")
ap.add_argument("--grid", type=float, nargs="+", default=[0.03, 0.1, 0.3, 1.0], help="omega (LJ units)")
ap.add_argument("--fracs", type=float, nargs="+", default=[1.0, 0.7, 0.5], help="exponent upper end / omega_0")
ap.add_argument("--zmax", type=float, default=3.0)
ap.add_argument("--nboot", type=int, default=400)
ap.add_argument("--min-modes", type=int, default=20)
a = ap.parse_args()


def boot_stat(e, f, nboot, seed):
    """f(idx) on all IS and its bootstrap standard deviation over parents."""
    v0 = f(np.arange(e.n))
    v = np.array([f(k) for k in e.boots(nboot, seed)], float)
    return v0, float(np.nanstd(v, axis=0)) if np.ndim(v0) == 0 else np.nanstd(v, axis=0)


def logF(e, xg, which, eps, nboot, seed):
    """log10 of F / F_> / F_< on xg, its bootstrap error, and the pooled mode count below each x."""
    m = {"all": None, "gt": True, "lt": False}[which]
    C = np.array([np.searchsorted(np.sort(w if m is None else w[(y > eps) == m]), xg)
                  for w, y in zip(e.W, e.Y)], float)
    cnt = e._counts(eps, which)
    f = lambda k: np.log10(np.maximum(C[k].sum(0), 1e-300) / max(cnt[k].sum(), 1))
    v, s = boot_stat(e, f, nboot, seed)
    return v, s, C.sum(0)


def row(name, x, sx, y, sy, zmax, fails, fmt="{:.4g}"):
    d = x - y
    s = np.hypot(sx, sy)
    z = d / s if s > 0 else np.inf * np.sign(d) if d else 0.0
    flag = "" if abs(z) < zmax else " **"
    if flag:
        fails.append(name)
    print(f"| {name} | {fmt.format(x)} ± {sx:.2g} | {fmt.format(y)} ± {sy:.2g} | {d:+.3g} | {z:+.1f}{flag} |")


for spec in a.pairs:
    files, _, label = spec.partition("|")
    fo, _, fr = files.partition("=")
    ours, orig = fl.Ensemble(fo, reduced=False), fl.Ensemble(fr, reduced=False)
    label = label or os.path.basename(fo)
    print(f"\n### {label}\n")
    for e, tag in ((ours, "ours"), (orig, "original")):
        sad = e.n_saddles if e.saddles_known else "unknown"
        print(f"- {tag}: `{os.path.basename(e.path)}`, N = {e.N}, {e.n} minima, {len(e.groups)} parents, "
              f"saddles excluded {sad}, omega_0 = {e.omega0:.3f}, "
              f"{'partial spectrum up to ' + format(e.wcap, '.3g') if e.partial else 'all modes'}")
    if ours.N != orig.N:
        print(f"- **warning: N differs ({ours.N} vs {orig.N})**")
    eps = fl.eps_value(a.eps, ours.N)
    print("\n| quantity | ours | original | ours − orig | z |\n|---|---|---|---|---|")
    fails = []
    for stat, fn in (("mean", np.mean), ("median", np.median)):
        eo, er = ours.col("epot"), orig.col("epot")
        if np.all(np.isfinite(eo)) and np.all(np.isfinite(er)):
            x, sx = boot_stat(ours, lambda k: fn(eo[k]), a.nboot, 1)
            y, sy = boot_stat(orig, lambda k: fn(er[k]), a.nboot, 2)
            row(f"E_IS/N {stat}", x, sx, y, sy, a.zmax, fails, "{:.5f}")
    x, sx = boot_stat(ours, lambda k: sum((ours.Y[i] <= eps).sum() for i in k) / ours.nmodes[k].sum(), a.nboot, 3)
    y, sy = boot_stat(orig, lambda k: sum((orig.Y[i] <= eps).sum() for i in k) / orig.nmodes[k].sum(), a.nboot, 4)
    row(f"f_< (eps = {eps:.3g})", x, sx, y, sy, a.zmax, fails, "{:.3g}")
    xg = np.array(a.grid, float)
    cap = min(ours.wcap, orig.wcap)
    for which, name in (("all", "F"), ("gt", "F_>"), ("lt", "F_<")):
        vo, so, no = logF(ours, xg, which, eps, a.nboot, 5)
        vr, sr, nr = logF(orig, xg, which, eps, a.nboot, 6)
        for j, w in enumerate(xg):
            if w < cap and min(no[j], nr[j]) >= a.min_modes:
                row(f"log10 {name}({w:g})", vo[j], so[j], vr[j], sr[j], a.zmax, fails, "{:.3f}")
    for f in a.fracs:
        top = f * ours.omega0
        if top >= cap:
            continue
        bo, so, no = ours.draft_exponent(top, eps, nskip=1, nboot=a.nboot)
        br, sr, nr = orig.draft_exponent(top, eps, nskip=1, nboot=a.nboot)
        if np.isfinite(bo) and np.isfinite(br):
            row(f"beta (top {f:g} omega_0; {no}/{nr} modes)", bo, so, br, sr, a.zmax, fails, "{:.2f}")
    verdict = "**agree**" if not fails else f"**differ** in {', '.join(fails)}"
    print(f"\nVerdict (|z| < {a.zmax:g}): {verdict}")
