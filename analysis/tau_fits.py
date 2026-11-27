#!/usr/bin/env python3
"""Consistent fits of tau_alpha(T): Arrhenius, parabolic, VFT (+ the other forms of Berthier & Ediger).

Framework (Berthier & Ediger, J. Chem. Phys. 153, 044501 (2020), Sec. III A): every form is activated dynamics,
tau = tau_inf exp(E(T)/T), and differs only in the apparent activation energy E(T). So every fit here is done the
same way:
  * variable  y = log10 tau  against  x = 1/T  (the Angell-plot axes);
  * weights   sigma_y = max(err/tau, --rel-floor) / ln 10  (quoted errors understate scatter between windows, so a
              relative floor, default 5 %, keeps a few very precise high-T points from dominating);
  * form      y = a + b g_s(x)  -- linear in (a, b), with at most one shape parameter s that is profiled
              (grid + bounded refinement), so there are no starting values and no parameter stuck on a bound
              unless the data really push it there (reported as "at bound");
  * window    the onset T_o is where the high-T Arrhenius law breaks down (B&E Fig. 1): the lowest T such that an
              Arrhenius fit over all T >= T_o stays within --arr-tol (default 10 %) of every point. tau_o = fit at T_o.
              Super-Arrhenius forms are fitted on T <= T_o (the fragile regime, 1 <= tau/tau_o), Arrhenius on T >= T_o
              (its extension to low T is B&E's lower bound for the extrapolation). Override with --window.

Forms (s = shape parameter, profiled):
  arrhenius   y = a + b x                                  E = b ln10 (constant)
  parabolic   y = a + b x + c x^2                          linear (3 params); ECG form ln(tau/tau_p) = J^2 (1/T - 1/T_p)^2
                                                           reported as J = sqrt(c ln10), T_p = -2c/b  (B&E's reference)
  vft         y = a + B/(T - T0)          s = T0           D = B ln10 / T0 (fragility); T0 < 0.99 min(T)
  vft2        y = a + B/(T - T0)^2        s = T0           B&E's delta = 2 VFT (more divergent)
  exp         y = a + b x^n               s = n            B&E "Exponential" (non-analytic; they use n = 3.8)
  myega       y = a + b x exp(C x)        s = C            Mauro et al. double exponential (no finite-T divergence)

Per fit: parameters, chi^2/dof, AIC, and (with --at / --decades) the extrapolated tau at given T and the T where tau
reaches tau_o * 10^k, each with a 16-84 % band from a parametric bootstrap (--boot resamples within sigma_y).

  python3 tau_fits.py tau_table_s45.txt                                  # all models/kinds, default forms
  python3 tau_fits.py tau_table_s45.txt --models minf --kinds swap --forms arrhenius,parabolic,vft --at 0.05 0.04
  python3 tau_fits.py tau_table_s45.txt --plot fits.png --decades 2 4    # B&E Fig. 2-style panels

Input: the tau table printed by plot_dynamics.py (model rho T kind tau err tau_red n reliable). Library use:
  from tau_fits import fit_all; res = fit_all(T, tau, err, forms=("arrhenius", "parabolic", "vft"))
"""
import argparse
import sys

import numpy as np
from scipy.optimize import minimize_scalar

LN10 = np.log(10.0)
FORMS = ("arrhenius", "parabolic", "vft", "vft2", "exp", "myega")
NPAR = {"arrhenius": 2, "parabolic": 3, "vft": 3, "vft2": 3, "exp": 3, "myega": 3}


# ---------------------------------------------------------------- one form, one shape value: weighted linear LSQ
def _basis(form, x, s):
    T = 1.0 / x
    if form == "arrhenius":
        return [x]
    if form == "parabolic":
        return [x, x * x]
    if form == "vft":
        return [1.0 / (T - s)]
    if form == "vft2":
        return [1.0 / (T - s) ** 2]
    if form == "exp":
        return [x ** s]
    if form == "myega":
        return [x * np.exp(s * x)]
    raise ValueError(form)


def _lsq(form, x, y, w, s):
    A = np.column_stack([np.ones_like(x)] + _basis(form, x, s))
    coef, *_ = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)
    chi2 = float(np.sum(((A @ coef - y) * w) ** 2))
    return coef, chi2


def _shape_range(form, x):
    Tmin = 1.0 / x.max()
    return {"vft": (0.0, 0.99 * Tmin), "vft2": (0.0, 0.99 * Tmin), "exp": (1.0, 8.0),
            "myega": (0.0, 5.0 * Tmin)}.get(form)          # myega C in units of 1/T: up to 5 T_min is ample


def fit_form(form, x, y, sig):
    """Fit one form on (x = 1/T, y = log10 tau, sigma_y). Returns dict(form, coef, s, chi2, dof, aic, at_bound)."""
    w = 1.0 / sig
    rng = _shape_range(form, x)
    if rng is None:
        coef, chi2 = _lsq(form, x, y, w, None)
        s, at_bound = None, False
    else:
        grid = np.linspace(*rng, 400)
        chis = np.array([_lsq(form, x, y, w, g)[1] for g in grid])
        i = int(np.nanargmin(chis))
        lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
        r = minimize_scalar(lambda g: _lsq(form, x, y, w, g)[1], bounds=(lo, hi), method="bounded",
                            options={"xatol": 1e-6 * (rng[1] - rng[0])})
        s = float(r.x) if r.fun <= chis[i] else float(grid[i])
        coef, chi2 = _lsq(form, x, y, w, s)
        at_bound = abs(s - rng[0]) < 1e-3 * (rng[1] - rng[0]) or abs(s - rng[1]) < 1e-3 * (rng[1] - rng[0])
    k = NPAR[form]
    dof = max(len(x) - k, 1)
    return dict(form=form, coef=coef, s=s, chi2=chi2, dof=dof, aic=chi2 + 2 * k, at_bound=at_bound, n=len(x))


def predict(f, T):
    """log10 tau of fit f at temperatures T (nan where a VFT form is past its divergence)."""
    T = np.asarray(T, float)
    x = 1.0 / T
    if f["form"] in ("vft", "vft2"):
        ok = T > f["s"]
        out = np.full_like(T, np.nan)
        out[ok] = f["coef"][0] + f["coef"][1] * _basis(f["form"], x[ok], f["s"])[0]
        return out
    A = np.column_stack([np.ones_like(x)] + _basis(f["form"], x, f["s"]))
    return A @ f["coef"]


def describe(f):
    a, b = f["coef"][0], f["coef"][1]
    if f["form"] == "arrhenius":
        return f"log10 tau_inf={a:.3f}  E={b * LN10:.4g}"
    if f["form"] == "parabolic":
        c = f["coef"][2]
        txt = f"a={a:.3f} b={b:.4g} c={c:.4g}"
        if c > 0 and b < 0:
            txt += f"  [ECG: J={np.sqrt(c * LN10):.4g}, T_p={-2 * c / b:.4g}]"
        return txt
    if f["form"] == "vft":
        return f"log10 tau_inf={a:.3f}  B={b:.4g}  T0={f['s']:.4g}  D={b * LN10 / f['s'] if f['s'] > 0 else np.inf:.3g}"
    if f["form"] == "vft2":
        return f"log10 tau_inf={a:.3f}  B={b:.4g}  T0={f['s']:.4g}"
    if f["form"] == "exp":
        return f"a={a:.3f}  b={b:.4g}  n={f['s']:.3f}"
    if f["form"] == "myega":
        return f"a={a:.3f}  K={b * LN10:.4g}  C={f['s']:.4g}"
    return ""


# ---------------------------------------------------------------- onset and windows (B&E: tau rescaled by tau_o)
def onset(T, y, sig, tol=0.10, nmin=3):
    """Lowest T_o such that an Arrhenius fit over T >= T_o is within tol (relative) of every point.
    Returns (T_o, arrhenius fit on T >= T_o) or (None, None) if even the nmin highest points are not Arrhenius."""
    o = np.argsort(-T)
    best = (None, None)
    for k in range(nmin, len(T) + 1):
        sel = o[:k]
        f = fit_form("arrhenius", 1 / T[sel], y[sel], sig[sel])
        if np.max(np.abs(10 ** (y[sel] - predict(f, T[sel])) - 1)) <= tol:
            best = (float(T[sel].min()), f)
        else:
            break
    return best


def t_at(f, logtau_target, Tlo, Thi):
    """T in [Tlo, Thi] where the fit reaches log10 tau = target (bisection on the monotone branch), or nan."""
    g = lambda T: predict(f, np.array([T]))[0] - logtau_target
    if f["form"] in ("vft", "vft2"):                       # stay on the branch above the divergence
        Tlo = max(Tlo, f["s"] * (1 + 1e-9) + 1e-12)
    a, b = Tlo, Thi
    ga, gb = g(a), g(b)
    if not (np.isfinite(ga) and np.isfinite(gb)) or ga * gb > 0:
        return np.nan
    for _ in range(80):
        m = 0.5 * (a + b); gm = g(m)
        if not np.isfinite(gm):
            a, ga = m, np.inf
            continue
        if ga * gm <= 0:
            b, gb = m, gm
        else:
            a, ga = m, gm
    return 0.5 * (a + b)


def fit_all(T, tau, err, forms=("arrhenius", "parabolic", "vft"), rel_floor=0.05, arr_tol=0.10, window=None,
            boot=200, at=(), decades=(), seed=1):
    """Fit every form in a consistent way (see module doc). Returns dict(onset, fits, extrap)."""
    T, tau, err = (np.asarray(v, float) for v in (T, tau, err))
    y = np.log10(tau)
    sig = np.maximum(err / tau, rel_floor) / LN10
    To, farr = onset(T, y, sig, arr_tol)
    if To is None:
        To = float(T.max())
    log_tau_o = float(predict(farr, [To])[0]) if farr is not None else float(y[np.argmax(T)])
    out = dict(T_o=To, log_tau_o=log_tau_o, fits={}, extrap={}, n=len(T))
    rng = np.random.default_rng(seed)
    for form in forms:
        if window is not None:
            sel = (T >= window[0] - 1e-12) & (T <= window[1] + 1e-12)
        elif form == "arrhenius":
            sel = T >= To - 1e-12
        else:
            sel = T <= To + 1e-12
        if sel.sum() < NPAR[form] + 1:
            continue
        x, yy, ss = 1 / T[sel], y[sel], sig[sel]
        f = fit_form(form, x, yy, ss)
        f["window"] = (float(T[sel].min()), float(T[sel].max()))
        out["fits"][form] = f
        # parametric bootstrap for the extrapolations
        targets = [("tau", t) for t in at] + [("T", k) for k in decades]
        if not targets:
            continue
        Tlo = 0.3 * T.min()
        samples = {tg: [] for tg in targets}
        for _ in range(boot if boot else 0):
            fb = fit_form(form, x, yy + rng.normal(0, ss), ss)
            for tg in targets:
                samples[tg].append(predict(fb, [tg[1]])[0] if tg[0] == "tau"
                                   else t_at(fb, log_tau_o + tg[1], Tlo, To))
        ex = {}
        for tg in targets:
            v0 = predict(f, [tg[1]])[0] if tg[0] == "tau" else t_at(f, log_tau_o + tg[1], Tlo, To)
            s_ = np.array(samples[tg], float)
            s_ = s_[np.isfinite(s_)]
            lo, hi = (np.percentile(s_, [16, 84]) if len(s_) > 10 else (np.nan, np.nan))
            ex[tg] = (v0, lo, hi, len(s_) / max(boot, 1))
        out["extrap"][form] = ex
    return out


# ---------------------------------------------------------------- CLI
def read_table(path):
    rows = []
    for line in open(path):
        f = line.split()
        if len(f) == 9 and f[3] in ("md", "swap"):
            try:
                rows.append((f[0], float(f[2]), f[3], float(f[4]), float(f[5])))
            except ValueError:
                pass
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("table")
    ap.add_argument("--models", default="poly,m2,minf")
    ap.add_argument("--kinds", default="md,swap")
    ap.add_argument("--forms", default="arrhenius,parabolic,vft",
                    help=f"comma list from {','.join(FORMS)} (default arrhenius,parabolic,vft)")
    ap.add_argument("--rel-floor", type=float, default=0.05, help="minimum relative error per point (default 0.05)")
    ap.add_argument("--arr-tol", type=float, default=0.10, help="Arrhenius tolerance that defines the onset")
    ap.add_argument("--window", type=float, nargs=2, help="fit every form on Tmin Tmax instead of the onset split")
    ap.add_argument("--at", type=float, nargs="*", default=[], help="report extrapolated tau at these T")
    ap.add_argument("--decades", type=float, nargs="*", default=[],
                    help="report T where tau/tau_o = 10^k for these k")
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--plot", help="write a figure (one panel per kind; data, fits, extrapolation dashed)")
    ap.add_argument("--logx", action="store_true",
                    help="log 1/T axis as in the draft's Fig. 4 (default linear 1/T, where Arrhenius is a straight line)")
    a = ap.parse_args()

    forms = a.forms.split(",")
    bad = [f for f in forms if f not in FORMS]
    if bad:
        sys.exit(f"unknown form(s) {bad}; choose from {FORMS}")
    rows = read_table(a.table)
    results = {}
    for kind in a.kinds.split(","):
        for m in a.models.split(","):
            r = [q for q in rows if q[0] == m and q[2] == kind]
            if len(r) < 4:
                continue
            T = np.array([q[1] for q in r]); tau = np.array([q[3] for q in r]); err = np.array([q[4] for q in r])
            res = fit_all(T, tau, err, forms, a.rel_floor, a.arr_tol, a.window, a.boot, a.at, a.decades)
            results[(m, kind)] = (T, tau, err, res)
            print(f"\n== {m} {kind}: {len(T)} points, T = {T.min():.3g}-{T.max():.3g}; onset T_o = {res['T_o']:.3g}, "
                  f"tau_o = {10 ** res['log_tau_o']:.3g}  (Arrhenius within {100 * a.arr_tol:.0f} % above T_o)")
            for form, f in res["fits"].items():
                flag = "  AT BOUND" if f["at_bound"] else ""
                print(f"  {form:9s} T {f['window'][0]:.3g}-{f['window'][1]:.3g} (n={f['n']})  chi2/dof="
                      f"{f['chi2'] / f['dof']:6.2f}  AIC={f['aic']:7.1f}  {describe(f)}{flag}")
                for tg, (v, lo, hi, frac) in res["extrap"].get(form, {}).items():
                    if tg[0] == "tau":
                        print(f"      tau(T={tg[1]:g}) = {10 ** v:.3g}  [{10 ** lo:.3g}, {10 ** hi:.3g}]")
                    else:
                        print(f"      T(tau/tau_o=1e{tg[1]:g}) = {v:.4g}  [{lo:.4g}, {hi:.4g}]"
                              + (f"  ({100 * frac:.0f} % of resamples reach it)" if frac < 0.95 else ""))
    if a.plot:
        _plot(a.plot, results, a.kinds.split(","), forms, a.logx)


def _plot(out, results, kinds, forms, logx=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.ticker
    import matplotlib.pyplot as plt
    COLOR = {"m2": "#d95f02", "minf": "#7570b3", "poly": "#1b9e77"}
    LS = {"arrhenius": ":", "parabolic": "-", "vft": "--", "vft2": "-.", "exp": (0, (5, 1, 1, 1)),
          "myega": (0, (1, 1))}
    fig, axes = plt.subplots(1, len(kinds), figsize=(4.4 * len(kinds), 3.8), squeeze=False)
    for ax, kind in zip(axes[0], kinds):
        for (m, k), (T, tau, err, res) in results.items():
            if k != kind:
                continue
            c = COLOR.get(m)
            ax.errorbar(1 / T, tau, yerr=err, fmt="o", ms=3, color=c, mfc="white", elinewidth=0.8, label=m)
            for form, f in res["fits"].items():
                Tg = np.linspace(0.75 * T.min(), T.max(), 400)
                yv = predict(f, Tg)
                inside = (Tg >= f["window"][0]) & (Tg <= f["window"][1])
                ax.plot(1 / Tg[inside], 10 ** yv[inside], ls=LS[form], color=c, lw=1.4)
                ax.plot(1 / Tg[Tg <= f["window"][0]], 10 ** yv[Tg <= f["window"][0]], ls=LS[form], color=c,
                        lw=0.8, alpha=0.6)
            ax.axvline(1 / res["T_o"], color=c, lw=0.6, alpha=0.4)
        for form in forms:
            ax.plot([], [], ls=LS[form], color="0.3", label=form)
        ax.set_yscale("log")
        if logx:
            ax.set_xscale("log")
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        ax.set_xlabel(r"$1/T$"); ax.set_ylabel(r"$\tau_\alpha$"); ax.set_title(kind)
        ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
