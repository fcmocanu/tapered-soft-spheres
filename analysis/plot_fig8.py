#!/usr/bin/env python3
"""The draft's Fig. 8 (cumulative densities of states of the m = inf minima for several minimisers), with the
draft's own definitions and style, plus the statistics of the low-frequency rattler tail with honest errors.

Inputs, one per minimiser, as  [name:]FILE  where FILE is either
  - an is_summary.py npz (our runs; the name defaults to min_<name>_ in the file name), or
  - an original eigendata npz (arr_0 = omega^2, arr_1 = PR, all minima concatenated, stored minimum by minimum
    with 3N - 3 or 3N values each; N from a number >= 500 in the file name, e.g. eigendata_01500.npz, or --N).
Names: cg, fire, hftn, lbfgs, sd, taken from min_<name>_ or eigendata_<name> in the file name, or given as name:FILE.

Definitions as in the original analysis notebook (and hence the draft's figures):
  omega in LJ units; modes with omega^2 > 1e-10 (numerical zeros excluded, their number is printed) and omega < 2;  F, F_>, F_< = rank / (n_IS * 3(N - 1)), all three normalised by the
  total number of non-zero modes; F_> keeps PR*N > 1 + eps, F_< keeps PR*N < 1 + eps; eps = 2e-3 by default;
  bands = binomial counting error 1.96 sqrt(y(1 - y)/n_modes) (--band none to omit).
Style: three stacked panels (a) F, (b) F_>, (c) F_<, shared log x, points with shaded bands, Set2 colours; HFTN keeps
the colour of the draft's "LBFGS" curve, the genuine L-BFGS gets a new one.

Tail statistics (printed): rattler-like (F_<) modes per minimum, in total and below omega = 1e-2 and 1e-3, with errors
from a bootstrap over blocks of --block consecutive minima (128 = one parent's quenches when the minima are stored in
parent order; this keeps the within-parent correlation in the error; our own runs have one minimum per parent and
are bootstrapped over minima), and each minimiser's difference to FIRE in
units of the combined error.

Usage
  plot_fig8.py OUT results/preprint_min_{cg,fire,hftn,lbfgs,sd}_minf.npz
  plot_fig8.py figures/fig08_original ORIG/eigendata_{cg,fire,hftn,sd}.npz
Writes OUT.png and OUT.pdf.
"""
import argparse
import os
import re
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAME = {"cg": "Conjugate Gradient", "fire": "FIRE", "hftn": "HFTN", "lbfgs": "L-BFGS", "sd": "Steepest Descent"}
COLOR = {"cg": "#66c2a5", "fire": "#fc8d62", "hftn": "#8da0cb", "lbfgs": "#a6d854", "sd": "#e78ac3"}
ORDER = ["cg", "fire", "hftn", "lbfgs", "sd"]
TAIL = (1e-2, 1e-3)

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("out")
ap.add_argument("specs", nargs="+")
ap.add_argument("--eps", type=float, default=2e-3)
ap.add_argument("--band", choices=["binom", "none"], default="binom")
ap.add_argument("--wmax", type=float, default=2.0)
ap.add_argument("--lammin", type=float, default=1e-10,
                help="eigenvalues below this are numerical zeros and are excluded (the notebook's cut; omega > 1e-5)")
ap.add_argument("--N", type=int, default=1500, help="particles, for original files without N in the name")
ap.add_argument("--block", type=int, default=128, help="minima per bootstrap block")
ap.add_argument("--nboot", type=int, default=2000)
a = ap.parse_args()


def load(spec):
    name, path = (spec.split(":", 1) if ":" in spec and not os.path.exists(spec) else (None, spec))
    d = np.load(path, allow_pickle=True)
    if "W" in d.files:                                         # is_summary.py npz
        N = int(d["N"])
        m = re.search(r"min_([a-z]+)_", os.path.basename(path))
        name = name or (m.group(1) if m else os.path.basename(path))
        W = [np.asarray(x, float) for x in d["W"]]
        w = np.concatenate(W); x = np.concatenate([np.asarray(p, float) for p in d["PR"]]) * N
        idx = np.repeat(np.arange(len(W)), [len(v) for v in W]); n = len(W)
        files = [os.path.basename(str(f)) for f in d["files"]] if "files" in d.files else [str(i) for i in range(n)]
        par = [re.sub(r"_(q|r)\d+$", "", f.replace(".dump", "")) for f in files]   # replicas of one parent share it
        grp = np.unique(par, return_inverse=True)[1]
    else:                                                      # original eigendata npz
        nums = [int(v) for v in re.findall(r"\d+", os.path.basename(path)) if int(v) >= 500]
        N = nums[0] if nums else a.N
        lam = d["arr_0"].ravel(); x = d["arr_1"].ravel() * N
        per = 3 * N - 3 if lam.size % (3 * N - 3) == 0 else 3 * N
        if lam.size % per:
            sys.exit(f"{path}: {lam.size} values is not a whole number of spectra of 3N - 3 or 3N (N = {N})")
        n = lam.size // per
        idx = np.arange(lam.size) // per
        w = np.sqrt(np.clip(lam, 0, None)); del lam
        m = re.search(r"eigendata_([a-z]+)", os.path.basename(path))
        name = name or (m.group(1) if m else os.path.basename(path))
        grp = np.arange(n) // a.block                          # 128 quenches per parent, stored in order
    wmin = np.sqrt(a.lammin)
    nz = int(((w > 0) & (w <= wmin)).sum())
    nzmin = len(np.unique(idx[(w > 0) & (w <= wmin)]))
    ok = (w > wmin) & (w < a.wmax)
    return name, dict(w=w[ok], x=x[ok], idx=idx[ok], n=n, N=N, grp=grp, nz=nz, nzmin=nzmin)


def group_boot(per_min, grp, nboot, rng):
    """Mean per minimum with a bootstrap over parents (groups of minima): parents drawn with replacement."""
    G = grp.max() + 1
    S = np.bincount(grp, weights=per_min, minlength=G); C = np.bincount(grp, minlength=G).astype(float)
    if G < 2:
        return per_min.mean(), np.nan, None
    k = rng.integers(0, G, (nboot, G))
    boot = S[k].sum(1) / C[k].sum(1)
    return S.sum() / C.sum(), boot.std(ddof=1), boot


sets = dict(load(s) for s in a.specs)
rng = np.random.default_rng(0)
fig, ax = plt.subplots(3, 1, figsize=(4.6, 8.4), sharex=True, gridspec_kw={"hspace": 0})
lo_all, floor = np.inf, np.inf
stats = {}
keys = [q for q in ORDER if q in sets] + [q for q in sets if q not in ORDER]
for k in keys:
    s = sets[k]
    tot = s["n"] * 3 * (s["N"] - 1)
    floor = min(floor, 1.0 / tot)
    lt = s["x"] < 1 + a.eps
    for i, sel in enumerate((np.ones_like(lt), ~lt, lt)):
        xs = np.sort(s["w"][sel])
        if not len(xs):
            continue
        y = np.arange(1, len(xs) + 1) / tot
        c = COLOR.get(k)
        ax[i].plot(xs, y, ".", ms=2.5, color=c, label=NAME.get(k, k) if i == 0 else None, rasterized=True)
        if a.band == "binom":
            e = 1.96 * np.sqrt(y * (1 - y) / tot)
            ax[i].fill_between(xs, np.maximum(y - e, 1e-12), y + e, color=c, alpha=0.35, lw=0, rasterized=True)
        lo_all = min(lo_all, xs[0])
    st = {}
    for lab, cut in (("all", np.inf),) + tuple((f"<{t:g}", t) for t in TAIL):
        per_min = np.bincount(s["idx"][lt & (s["w"] < cut)], minlength=s["n"]).astype(float)
        st[lab] = (per_min.sum(),) + group_boot(per_min, s["grp"], a.nboot, rng)
    stats[k] = st

print(f"eps = {a.eps:g}; per minimum; errors: bootstrap over parents (original files: blocks of {a.block} consecutive "
      f"minima; our runs: replicas grouped by file name)")
print(f"{'minimiser':18s} {'n_IS':>6s}  " + "  ".join(f"{'F_< ' + lab + ' (count; per 1000 minima)':>34s}"
                                                      for lab in ("all",) + tuple(f'<{t:g}' for t in TAIL)))
for k in keys:
    print(f"{NAME.get(k, k):18s} {sets[k]['n']:6d}  " + "  ".join(
        f"{int(c):8d}; {1e3 * m:9.2f} ± {1e3 * e:7.2f}      " for c, m, e, _ in stats[k].values()))
print(f"excluded as numerical zeros (0 < omega^2 <= {a.lammin:g}): " + ", ".join(
    f"{NAME.get(k, k)} {sets[k]['nz']} modes in {sets[k]['nzmin']} minima" for k in keys))
if "fire" in stats:
    print("difference to FIRE (in units of the combined error):")
    for k in keys:
        if k == "fire":
            continue
        z = [(stats[k][lab][1] - stats["fire"][lab][1]) / np.hypot(stats[k][lab][2], stats["fire"][lab][2])
             for lab in stats[k]]
        print(f"  {NAME.get(k, k):18s} " + ", ".join(f"{lab}: {v:+.1f}" for lab, v in zip(stats[k], z)))

labels = [r"$\mathcal{F}(\omega)$", r"$\mathcal{F}_{>}(\omega)$", r"$\mathcal{F}_{<}(\omega)$"]
for i, k in enumerate(ax):
    k.set_xscale("log"); k.set_yscale("log")
    k.set_ylim(0.3 * floor, 0.05)
    k.set_ylabel(labels[i])
    k.text(0.03, 0.95, f"({chr(97 + i)})", transform=k.transAxes, ha="left", va="top", fontsize=12, weight="bold")
ax[2].set_xlim(0.5 * lo_all, a.wmax)
ax[2].set_xlabel(r"$\omega$")
h, l = ax[0].get_legend_handles_labels()
ax[1].legend(h, l, loc="upper left", bbox_to_anchor=(0.02, 0.85), frameon=False, fontsize=9, markerscale=4)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(f"{a.out}.{ext}", dpi=300)
print(f"wrote {a.out}.png/.pdf")
