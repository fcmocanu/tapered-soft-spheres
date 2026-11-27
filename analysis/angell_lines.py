#!/usr/bin/env python
"""Line-only Angell plot (tau_alpha vs 1/T), styled like the draft's Fig. 4.

Reads the tau table that plot_dynamics.py prints (columns: model rho T kind tau
err tau_red n reliable) and draws one smooth curve per model and dynamics kind,
no markers: MD solid, swap dashed.

  python analysis/angell_lines.py figures/fig04.pdf figures/fig04_tue.txt --plain   (the paper's Fig. 4)

--style linear straight lines between the points in 1/T (default; Felix: no fits or splines)
--style vft    VFT fit of log tau over the data range (smooth, irons out single-sample scatter)
--style pchip  monotone interpolation of log tau vs 1/T through every point
--exclude      drop states, e.g. --exclude m2:swap:0.06
--points       also draw the state points with error bars (MD filled circles, swap open squares); the legend
               then names the two kinds of dynamics as well
--plain        draw everything solid/dashed; by default the curve is dotted from
               the highest flagged T down (reliable=False, or err/tau > --max-err)
--md-range / --swap-range  T limits (default MD 0.1-1.0, swap 0.06-0.6)
--logx         log 1/T axis (the draft's original log-log Fig. 4); default is the standard Angell plot,
               log tau against linear 1/T, where an Arrhenius law is a straight line
"""
import argparse
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from scipy.optimize import curve_fit
from scipy.interpolate import PchipInterpolator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figlib as fl  # noqa: E402

# draft Fig. 4: Dark2 colours; standard Angell axes (log tau vs 1/T) by default, --logx for the draft's log-log
LABEL = {"m2": r"$m=2$", "minf": r"$m=\mathsf{\infty}$", "poly": r"$m=2$ (poly)"}
COLOR = {"m2": "#d95f02", "minf": "#7570b3", "poly": "#1b9e77"}
LS = {"md": "-", "swap": "--"}


def read_table(path):
    rows = []
    for line in open(path):
        f = line.split()
        if len(f) == 9 and f[3] in ("md", "swap"):
            try:
                rows.append((f[0], float(f[1]), float(f[2]), f[3], float(f[4]),
                             float(f[5]), f[8] == "True"))
            except ValueError:
                pass
    return rows


def log_vft(T, ltau0, D, T0):
    return ltau0 + D * T0 / (T - T0) / np.log(10)

def curve(T, tau, style, Tgrid):
    lt = np.log10(tau)
    if style == "linear":                     # straight lines between the points in 1/T: locally Arrhenius
        o = np.argsort(1 / T)
        return np.interp(1 / Tgrid, (1 / T)[o], lt[o])
    if style == "pchip":
        x = 1 / T
        o = np.argsort(x)
        return PchipInterpolator(x[o], lt[o])(1 / Tgrid)
    p0 = (np.log10(tau[np.argmax(T)]) - 0.3, 5.0, 0.5 * T.min())
    p, _ = curve_fit(log_vft, T, lt, p0=p0,
                     bounds=([-5, 0.01, 0], [5, 1e4, 0.99 * T.min()]), maxfev=20000)
    return log_vft(Tgrid, *p)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("table")
    ap.add_argument("--style", choices=["vft", "pchip", "linear"], default="linear")
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--plain", action="store_true")
    ap.add_argument("--max-err", type=float, default=0.2)
    ap.add_argument("--points", action="store_true", help="also draw the data with error bars")
    ap.add_argument("--models", default="poly,m2,minf")
    ap.add_argument("--md-range", nargs=2, type=float, default=[0.1, 1.0])
    ap.add_argument("--swap-range", nargs=2, type=float, default=[0.06, 0.6])
    ap.add_argument("--logx", action="store_true", help="log 1/T axis (draft's log-log style)")
    ap.add_argument("--aspect", type=float, default=1.15,
                    help="width / height (golden-ratio panels look flat for five decades of tau)")
    a = ap.parse_args()

    excl = {(m, k, round(float(t), 4)) for m, k, t in (e.split(":") for e in a.exclude)}
    rows = [r for r in read_table(a.table) if (r[0], r[3], round(r[2], 4)) not in excl]
    rng = {"md": a.md_range, "swap": a.swap_range}

    fl.style()
    fig, ax = plt.subplots(figsize=(fl.COLUMN_W, fl.COLUMN_W / a.aspect))
    for m in a.models.split(","):
        for k in ("md", "swap"):
            sel = [r for r in rows if r[0] == m and r[3] == k
                   and rng[k][0] - 1e-9 <= r[2] <= rng[k][1] + 1e-9]
            if len(sel) < 4:
                continue
            T = np.array([r[2] for r in sel]); tau = np.array([r[4] for r in sel])
            bad = np.array([(not r[6]) or r[5] > a.max_err * r[4] for r in sel])
            Tg = np.linspace(T.min(), T.max(), 400)
            y = 10 ** curve(T, tau, a.style, Tg)
            Tsafe = T[bad].max() if bad.any() else 0
            lab = LABEL.get(m, m) if k == "md" else None
            if a.points:
                err = np.array([r[5] for r in sel])
                ax.errorbar(1 / T, tau, yerr=err, fmt="o" if k == "md" else "s", ms=2.5, color=COLOR.get(m),
                            mfc=COLOR.get(m) if k == "md" else "white", mew=0.6, elinewidth=0.6, capsize=1,
                            clip_on=False)
            if a.plain or not bad.any():
                ax.plot(1 / Tg, y, LS[k], color=COLOR.get(m), label=lab)
            else:
                hi = Tg >= Tsafe
                lo = Tg <= Tg[hi].min()
                ax.plot(1 / Tg[hi], y[hi], LS[k], color=COLOR.get(m), label=lab)
                ax.plot(1 / Tg[lo], y[lo], ":", color=COLOR.get(m))
    if a.logx:
        ax.set_xscale("log")
    else:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_yscale("log")
    ax.set_xlabel(r"$1/T$")
    ax.set_ylabel(r"$\tau_\alpha$")

    # tight axes: the drawn curves span exactly the data, so the frame does too
    xy = np.concatenate([ln.get_xydata() for ln in ax.get_lines() if len(ln.get_xdata())] or [np.zeros((0, 2))])
    if len(xy):
        ax.set_xlim(xy[:, 0].min(), xy[:, 0].max())
        ax.set_ylim(xy[:, 1].min(), xy[:, 1].max())

    if a.points:
        # colour = model; line style and symbol = dynamics, as two neutral entries
        h, lab = ax.get_legend_handles_labels()
        h = [Line2D([], [], color=x.get_color(), ls="-") for x in h]
        mk = dict(color="0.25", ms=2.5, mew=0.6)
        h += [Line2D([], [], ls=LS["md"], marker="o", mfc="0.25", **mk),
              Line2D([], [], ls=LS["swap"], marker="s", mfc="white", **mk)]
        ax.legend(h, lab + ["MD", "swap"], frameon=False, loc="upper left")
    else:
        ax.legend(frameon=False, loc="upper left")
    fl.tight(fig)
    fig.savefig(a.out, dpi=200)


if __name__ == "__main__":
    main()
