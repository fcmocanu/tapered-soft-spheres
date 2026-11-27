"""Reference implementation of the three pair potentials of the LAMMPS styles
lj/polysoft (poly), lj/msoft (m2), lj/expsoft (minf).

    sigma_ij = (s_i+s_j)/2 * (1 - nonadd |s_i - s_j|),   r_c = xcut sigma_ij
    poly : V = (s/r)^12 + c0 + c2 (r/s)^2 + c4 (r/s)^4
    m2   : V = xcut^-12 (x^-12 - 1) tanh(kappa (1-x^2)^2),         x = r/r_c
    minf : V = xcut^-12 (x^-12 - 1) tanh(kappa exp(x/(2(x-1))))

Exact first and second radial derivatives are generated symbolically.
"""
import numpy as np
import sympy as sp

XCUT = 1.25
NONADD = 0.2
KAPPA = 6.0
MODELS = ("poly", "m2", "minf")
LAMMPS_STYLE = {"poly": "lj/polysoft", "m2": "lj/msoft", "minf": "lj/expsoft"}


def sigma_ij(si, sj, nonadd=NONADD):
    return 0.5 * (si + sj) * (1.0 - nonadd * np.abs(si - sj))


_cache = {}


def _funcs(model, xcut=XCUT, kappa=KAPPA):
    key = (model, xcut, kappa)
    if key in _cache:
        return _cache[key]
    r, s = sp.symbols("r s", positive=True)
    xc = sp.nsimplify(xcut)
    if model == "poly":
        c0, c2, c4 = -28 * xc**-12, 48 * xc**-14, -21 * xc**-16
        V = (s / r) ** 12 + c0 + c2 * (r / s) ** 2 + c4 * (r / s) ** 4
    else:
        x = r / (xc * s)
        T = (1 - x**2) ** 2 if model == "m2" else sp.exp(x / (2 * (x - 1)))
        V = xc**-12 * (x**-12 - 1) * sp.tanh(kappa * T)
    dV = sp.diff(V, r)
    d2V = sp.diff(dV, r)
    f = tuple(sp.lambdify((r, s), e, "numpy") for e in (V, dV, d2V))
    _cache[key] = f
    return f


def pair(model, r, sij, xcut=XCUT, kappa=KAPPA):
    """Return V, V'(r), V''(r) for arrays r, sij (zero beyond r_c)."""
    r = np.asarray(r, float)
    sij = np.asarray(sij, float)
    fV, fd1, fd2 = _funcs(model, xcut, kappa)
    inside = r < xcut * sij
    V = np.zeros_like(r); d1 = np.zeros_like(r); d2 = np.zeros_like(r)
    with np.errstate(all="ignore"):
        ri, si = r[inside], sij[inside]
        V[inside] = fV(ri, si)
        d1[inside] = fd1(ri, si)
        d2[inside] = fd2(ri, si)
    return V, d1, d2


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    for m in MODELS:
        s = rng.uniform(0.75, 1.6, 2000)
        r = rng.uniform(0.7, 0.9999, 2000) * XCUT * s
        V, d1, d2 = pair(m, r, s)
        h = 1e-6
        Vp, _, _ = pair(m, r + h, s); Vm, _, _ = pair(m, r - h, s)
        d1p = pair(m, r + h, s)[1]; d1m = pair(m, r - h, s)[1]
        e1 = np.max(np.abs((Vp - Vm) / (2 * h) - d1) / np.maximum(1, np.abs(d1)))
        e2 = np.max(np.abs((d1p - d1m) / (2 * h) - d2) / np.maximum(1, np.abs(d2)))
        vc = pair(m, np.array([XCUT * 0.999999999]), np.array([1.0]))
        print(f"{m:5s} dV rel err {e1:.1e}  d2V rel err {e2:.1e}  V,V',V'' just inside rc: "
              f"{vc[0][0]:.1e} {vc[1][0]:.1e} {vc[2][0]:.1e}")
