#!/usr/bin/env python3
"""L-BFGS minimisation of a configuration with the Python reference potential (LAMMPS has no
L-BFGS minimiser). Used for the minimiser comparison (paper Fig. 8): LAMMPS runs the same
100 MD steps (in.quench with -var minstyle none), this script minimises the result.
lammps/src/min_lbfgs.cpp (min_style lbfgs) is a port of this script to LAMMPS, ~15x faster; it follows the same
iterates to round-off (13 Oct test) and runs the continuations of stalled quenches (scripts/continue_quench.sh).

L-BFGS direction from the last m steps (two-loop recursion). Step length (--linesearch):
  quadratic (default)  the line search of LAMMPS CG/SD (min_modify line quadratic, the default; after
                       linemin_quadratic in src/min_linesearch.cpp): first trial alpha = min(1, dmax / max|h_i|),
                       accept the secant step on the force along h, else backtrack until the energy drop is
                       0.4 alpha F.h. One change: the secant step may go up to dmax / max|h_i| rather than 1,
                       because for L-BFGS the minimum along h sits near alpha = 1 (Newton-scaled step) and
                       capping at 1 rejects about half the secant steps once energy changes are unresolvable. It works on forces near the minimum, so it reaches small forces without
                       a polish (scipy's L-BFGS-B, judging steps by energy alone, stalls at a force norm ~1e-6).
  none                 force-only L-BFGS (as in ASE): take the step, capped at a largest particle
                       displacement of dmax, without checking the energy.
If the direction is not downhill, or the line search fails, the history is cleared and the step follows the
force; a second failure in a row stops the run, as a failed line search stops LAMMPS.

Usage: quench_lbfgs.py MODEL IN.data OUT.dump [--ftol 1e-10] [--maxiter 1000000] [--m 20] [--linesearch quadratic|none] [--dmax 0.1]
       [--maxtime SECONDS]   (stop after that wall time, keeping the configuration reached: stop time)
Converged when the 2-norm of the total force vector is <= ftol, the same criterion as LAMMPS minimize
(min_modify norm two, the default); at most maxiter iterations and 10 maxiter force evaluations, as LAMMPS. Writes OUT.dump (id q x y z,
as in.quench) and prints ISRESULT pe press fmax fnorm iterations evals resets stop.
"""
import argparse
import os
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from potential import pair, sigma_ij, XCUT  # noqa: E402
from hessian import read_config  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("inp"); ap.add_argument("out")
ap.add_argument("--ftol", "--gtol", dest="ftol", type=float, default=1e-10,
                help="2-norm of the total force vector, as LAMMPS ftol")
ap.add_argument("--maxiter", type=int, default=1000000)
ap.add_argument("--m", type=int, default=20, help="L-BFGS history length")
ap.add_argument("--linesearch", choices=("quadratic", "none"), default="quadratic")
ap.add_argument("--dmax", type=float, default=0.1, help="largest step, as LAMMPS min_modify dmax")
ap.add_argument("--maxtime", type=float, default=0,
                help="wall-clock limit in seconds (0: none): stop there and write the configuration reached, stop time")
a = ap.parse_args()

x, q, L = read_config(a.inp)
N = len(x)
rcut = XCUT * q.max() * 1.0000001


def efw(x):
    """Total energy, forces (N, 3) and virial sum r.f."""
    xw = x % L
    pr = cKDTree(xw, boxsize=L).query_pairs(rcut, output_type="ndarray")
    i, j = pr[:, 0], pr[:, 1]
    d = xw[i] - xw[j]; d -= L * np.round(d / L)
    r = np.linalg.norm(d, axis=1)
    V, d1, _ = pair(a.model, r, sigma_ij(q[i], q[j]))
    fp = (-d1 / r)[:, None] * d
    F = np.zeros((N, 3)); np.add.at(F, i, fp); np.add.at(F, j, -fp)
    return V.sum(), F, np.sum(-d1 * r)


def linemin_quadratic(x, e, F, h):
    """LAMMPS linemin_quadratic along h; returns (x, e, F, W, evals) or None if it fails."""
    fh0 = F.ravel() @ h
    alphamax = a.dmax / np.abs(h).max()                  # LAMMPS: also <= 1, its first trial step
    alpha, alphaprev, fhprev, eprev, ev = min(1.0, alphamax), 0.0, fh0, e, 0
    H = h.reshape(N, 3)
    while True:
        xa = x + alpha * H; ea, Fa, Wa = efw(xa); ev += 1
        fh = Fa.ravel() @ h; dfh = fh - fhprev
        if abs(fh) < 1e-28 or abs(dfh) < 1e-28:
            return None
        relerr = abs(1 - (0.5 * (alpha - alphaprev) * (fh + fhprev) + ea) / eprev)
        alpha0 = alpha - (alpha - alphaprev) * fh / dfh       # secant step on F.h
        if relerr <= 0.1 and 0 < alpha0 < alphamax:
            x0 = x + alpha0 * H; e0, F0, W0 = efw(x0); ev += 1
            if e0 - e < 1e-8:
                return x0, e0, F0, W0, ev
        de_ideal = -0.4 * alpha * fh0
        if ea - e <= de_ideal:
            return xa, ea, Fa, Wa, ev
        fhprev, eprev, alphaprev = fh, ea, alpha
        alpha *= 0.5
        if alpha <= 0 or de_ideal >= -1e-8:
            return None


t0 = time.monotonic()
e, F, W = efw(x)
S, Y = [], []                                            # last m steps s and force changes y = -(F' - F)
it = resets = 0; evals = 1; stop = "ftol"; failed = False
while np.linalg.norm(F) > a.ftol:
    if it >= a.maxiter or evals >= 10 * a.maxiter:
        stop = "maxiter"; break
    if a.maxtime and time.monotonic() - t0 > a.maxtime:
        stop = "time"; break
    g = -F.ravel(); al = []
    for s, y in reversed(list(zip(S, Y))):               # two-loop recursion: h = -H g
        al.append((s @ g) / (y @ s)); g = g - al[-1] * y
    z = g * ((S[-1] @ Y[-1]) / (Y[-1] @ Y[-1]) if S else 1e-2)
    for (s, y), ak in zip(zip(S, Y), reversed(al)):
        z = z + s * (ak - (y @ z) / (y @ s))
    h = -z
    if h @ F.ravel() <= 0:                               # not downhill: clear history, follow the force
        S, Y = [], []; h = 1e-2 * F.ravel(); resets += 1
    if a.linesearch == "quadratic":
        res = linemin_quadratic(x, e, F, h)
        if res is None:
            if failed or not S:
                stop = "linesearch"; break
            S, Y = [], []; resets += 1; failed = True; continue
        xn, en, Fn, Wn, ev = res; evals += ev; failed = False
    else:
        dmax = np.linalg.norm(h.reshape(N, 3), axis=1).max()
        if dmax > a.dmax:
            h = h * (a.dmax / dmax)
        xn = x + h.reshape(N, 3); en, Fn, Wn = efw(xn); evals += 1
    sn = (xn - x).ravel(); y = -(Fn - F).ravel()
    if sn @ y > 0:                                       # keep only curvature-positive pairs
        S.append(sn); Y.append(y)
        if len(S) > a.m:
            S.pop(0); Y.pop(0)
    x, e, F, W = xn, en, Fn, Wn
    it += 1
fnorm = np.linalg.norm(F); fmax = np.abs(F).max()
p = W / (3 * L ** 3)
x = x % L
with open(a.out, "w") as fh:
    fh.write(f"ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n{N}\nITEM: BOX BOUNDS pp pp pp\n")
    for _ in range(3):
        fh.write(f"{0.0:.16e} {L:.16e}\n")
    fh.write("ITEM: ATOMS id q x y z\n")
    for k in range(N):
        fh.write(f"{k + 1} {q[k]:.17g} {x[k, 0]:.17g} {x[k, 1]:.17g} {x[k, 2]:.17g}\n")
print(f"ISRESULT pe {e / N:.17g} press {p:.17g} fmax {fmax:.3e} fnorm {fnorm:.3e} iterations {it} evals {evals} resets {resets} stop {stop}")
