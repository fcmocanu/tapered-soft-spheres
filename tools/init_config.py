#!/usr/bin/env python3
"""Initial configuration for the polydisperse soft-sphere glass former.

Diameters: deterministic quantiles sigma_i = F^-1(i/(Nbase-1)) of P(sigma) ~ sigma^-3
on [0.73, 1.62] (paper, Sec. II A), rescaled to <sigma> = 1 (use --no-rescale to
keep the raw range), randomly assigned to particles.
With --base N0 the same set of N0 quantiles is used at every system size and tiled
N/N0 times, so all sizes share one diameter set and an identical size distribution by
construction (default: --base 1500; used only when N is a multiple of N0 and N >= N0,
otherwise N own quantiles are used, e.g. for quick tests at N = 500).
Positions: periodic 3D Bridson Poisson-disk sampling; if more than N points
are produced, a random subset of N is kept.

Writes a LAMMPS data file (atom_style charge, diameter in the q column).
Usage: init_config.py N seed out.data [--rho 1.0] [--rmin 0.8] [--no-rescale] [--base 1500]
"""
import argparse
import numpy as np

SMIN, SMAX = 0.73, 1.62


def quantiles(n, rescale=True):
    """n deterministic quantiles of P(sigma) ~ sigma^-3 on [SMIN, SMAX]."""
    u = np.arange(n) / (n - 1.0)
    d = (SMIN**-2 - u * (SMIN**-2 - SMAX**-2)) ** -0.5
    return d / d.mean() if rescale else d


def diameters(N, rescale=True, base=None):
    """Diameter set for N particles. With `base`, the same `base` quantiles are tiled
    N/base times, so every system size shares one diameter set."""
    if not base or N < base or N % base:
        return quantiles(N, rescale)          # own quantile set (e.g. quick tests at N = 500)
    return np.tile(quantiles(base, rescale), N // base)


def bridson_periodic(L, rmin, rng, k=30):
    cell = rmin / np.sqrt(3.0)
    ng = int(np.floor(L / cell))
    cell = L / ng
    grid = -np.ones((ng, ng, ng), dtype=np.int64)
    pts = []
    active = []

    def idx(p):
        return tuple((p // cell).astype(int) % ng)

    def ok(p):
        c = np.array(idx(p))
        for dx in (-2, -1, 0, 1, 2):
            for dy in (-2, -1, 0, 1, 2):
                for dz in (-2, -1, 0, 1, 2):
                    g = grid[(c[0] + dx) % ng, (c[1] + dy) % ng, (c[2] + dz) % ng]
                    if g >= 0:
                        d = p - pts[g]
                        d -= L * np.round(d / L)
                        if d @ d < rmin * rmin:
                            return False
        return True

    p0 = rng.uniform(0, L, 3)
    pts.append(p0); grid[idx(p0)] = 0; active.append(0)
    while active:
        a = active[rng.integers(len(active))]
        found = False
        for _ in range(k):
            v = rng.normal(size=3); v /= np.linalg.norm(v)
            p = (pts[a] + v * rmin * rng.uniform(1, 2)) % L
            if ok(p):
                pts.append(p); grid[idx(p)] = len(pts) - 1; active.append(len(pts) - 1)
                found = True
                break
        if not found:
            active.remove(a)
    return np.array(pts)


def write_data(fn, pos, diam, L, title):
    N = len(pos)
    with open(fn, "w") as f:
        f.write(f"{title}\n\n{N} atoms\n1 atom types\n\n")
        f.write(f"0.0 {L:.16e} xlo xhi\n0.0 {L:.16e} ylo yhi\n0.0 {L:.16e} zlo zhi\n\n")
        f.write("Masses\n\n1 1.0\n\nAtoms # charge\n\n")
        for i in range(N):
            f.write(f"{i+1} 1 {diam[i]:.16e} {pos[i,0]:.16e} {pos[i,1]:.16e} {pos[i,2]:.16e}\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("N", type=int)
    ap.add_argument("seed", type=int)
    ap.add_argument("out")
    ap.add_argument("--rho", type=float, default=1.0)
    ap.add_argument("--rmin", type=float, default=0.8)
    ap.add_argument("--no-rescale", action="store_true")
    ap.add_argument("--base", type=int, default=1500,
                    help="tile this many distinct quantile diameters (0 = one set of N)")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    L = (a.N / a.rho) ** (1 / 3)
    rmin = a.rmin * a.rho ** (-1 / 3)
    while True:
        pts = bridson_periodic(L, rmin, rng)
        if len(pts) >= a.N:
            break
        rmin *= 0.97
    pos = pts[rng.choice(len(pts), a.N, replace=False)]
    d = diameters(a.N, not a.no_rescale, a.base)[rng.permutation(a.N)]
    write_data(a.out, pos, d, L, f"polydisperse IPL N={a.N} rho={a.rho} seed={a.seed} rmin={rmin:.3f}")
    print(f"N={a.N} L={L:.4f} base={a.base or a.N} distinct={len(np.unique(d))} "
          f"Bridson points={len(pts)} rmin={rmin:.3f} "
          f"<d>={d.mean():.6f} range=[{d.min():.4f},{d.max():.4f}]")
