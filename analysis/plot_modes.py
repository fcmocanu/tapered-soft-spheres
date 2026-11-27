#!/usr/bin/env python3
"""Cumulative densities of states of any set of IS ensembles (is_summary.py npz files),
in the notation of the paper (arXiv:2609.12665):
  F(w)   fraction of (non-zero) modes with frequency below w
  F_>(w) modes with PR > (1 + eps)/N, i.e. PR*N - 1 > eps     (non-phononic, filtered)
  F_<(w) modes with PR < (1 + eps)/N                          (ultralocal, rattler-like)
all three divided by the number of non-zero modes, 3N - 3 per minimum, as in the preprint's figures,
so F = F_< + F_> (--norm set divides F_> and F_< by their own set sizes, the preprint's Eq. (8) as
printed). Default --eps 1, the paper's cut (Felix, 16 Oct): modes on more than about two particles; near-floor checks
--eps 2floor (2x the momentum floor of each N, 2.7e-3 at N = 1500) or floor+<d>; the preprint cut a fixed 2e-3.
The F, F_> and F_< panels share one y axis (--ylim; default from the lowest mode to 0.2, or 1.2).
Frequencies are scaled by the Debye frequency omega_D of each ensemble's own moduli (so sizes,
temperatures and densities compare directly), and the first transverse phonon omega_0 is marked;
--lj plots omega in LJ units, as in the paper's original figures.

Each SPEC is  file.npz[|label[|linestyle]]  (quote it in the shell). Colour follows the model
(from the npz or the _m2/_minf/_poly file suffix); linestyle: solid, dashed, dotted, dashdot.

Panels (--panels, comma separated, in order; paper figure in brackets):
  PR     PR*N - 1 of every mode, with the threshold eps
  PReach one PR panel per ensemble                                            [Fig. 5]
  F      F(omega), all modes                                                  [Figs. 6, 8, 10, 11]
  Fgt    F_>(omega) with bootstrap band; --unfiltered adds F dashed; with --fitx the
         power-law fit is drawn and its exponent written
  Flt    F_<(omega)
  Fgt4   F_>(omega)/omega^4                                                   [Fig. 7 top]
  Fgt5   F_>(omega)/omega^5                                                   [Fig. 7 bottom]
  loc    local exponent of D(omega) = d ln F_>/d ln omega - 1
omega_0 (first transverse phonon) is marked in every panel; the fit window is shaded.

Paper layouts (arXiv:2609.12665): panels stacked in one column with a shared x axis, as in the
draft (--cols puts them side by side). F_< is drawn only for ensembles with >= --min-lt modes in it.
  Fig. 5   --panels PReach --letters                       (poly, m = 2, m = inf)
  Fig. 6   --panels F,Fgt,Flt --letters                    (three models)
  Fig. 7   --panels Fgt4,Fgt5
  Fig. 8   --panels F,Fgt,Flt --letters --colors distinct  (FIRE, CG, SD, L-BFGS; Dark2)
  Fig. 10  --panels F,Fgt,Flt --letters --colors rocket:0.1:0.8 (N = 1500 ... 12000, dark to light)
  Fig. 11  --panels F,Fgt,Flt --letters --colors blue2red  (T_p = 0.06 ... 1.0, coolwarm: cool = low T_p, as the draft)

Examples
  plot_modes.py fig5-7.png rho1_N1500_m2.npz rho1_N1500_minf.npz --panels PR,F,Fgt4,Fgt5
  plot_modes.py figB.png "r1_m2.npz|m=2, rho=1" "r1_minf.npz|m=inf, rho=1" \\
      "r12_m2.npz|m=2, rho=1.2|dashed" "r12_minf.npz|m=inf, rho=1.2|dashed" \\
      --panels Fgt,loc --fitx 0.03 0.10
Older npz files without a stored density need --rho.
"""
import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figlib as fl  # noqa: E402

ALIASES = {"F>": "Fgt", "F<": "Flt", "F>4": "Fgt4", "F>5": "Fgt5", "F4": "Fgt4", "F5": "Fgt5"}

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("out")
ap.add_argument("specs", nargs="+")
ap.add_argument("--panels", default="F,Fgt")
ap.add_argument("--eps", default="1", help="PR*N - 1 threshold: a number (paper: 1; preprint: 2e-3), <c>floor = c times the momentum floor of each N (2floor = 2.7e-3 at N = 1500), or floor+<d> = the floor plus d (figlib.eps_value)")
ap.add_argument("--lj", action="store_true", help="omega in LJ units (the paper's original axes) instead of omega/omega_D")
ap.add_argument("--fitx", type=float, nargs=2, default=None, help="fit window (axis units)")
ap.add_argument("--unfiltered", action="store_true")
ap.add_argument("--rho", type=float, default=None)
ap.add_argument("--xlim", type=float, nargs=2, default=None)
ap.add_argument("--draft-style", action="store_true",
                help="PR panels as in the draft's Fig. 5: open circles, label inside, no omega_0 line")
DRAFT_L = {"poly": r"$m = 2$ (poly)", "m2": r"$m = 2$", "minf": r"$m = \mathsf{\infty}$"}
def draft_key(label):
    s = label.lower()
    return "poly" if "poly" in s else "minf" if "inf" in s else "m2"
ap.add_argument("--ylim", type=float, nargs=2, default=None,
                help="F, F_> and F_< panels, one shared y axis (default: the decade below the 3rd mode of the "
                     "largest ensemble, to 0.2; 1.2 with --lj or --norm set)")
ap.add_argument("--ylim-lt", type=float, nargs=2, default=None, help="F_< panel only, if it must differ from --ylim")
ap.add_argument("--norm", choices=("all", "set"), default="all",
                help="all: F, F_>, F_< divided by all non-zero modes (preprint figures); set: each by its own set")
ap.add_argument("--ylim-scaled", type=float, nargs=2, default=None, help="Fgt4/Fgt5 panels")
ap.add_argument("--no-legend", action="store_true")
ap.add_argument("--min-lt", type=int, default=10,
                help="draw F_< only for ensembles with at least this many modes in the set (default 10)")
ap.add_argument("--colors", default="model",
                help="model colours (default, Dark2); distinct: Dark2 in order (minimisers, Fig. 8); dark2light: "
                     "shades of the first model's colour; blue2red: coolwarm; or a colormap NAME[:lo:hi] sampled "
                     "evenly, e.g. rocket:0.1:0.8 (sizes, Fig. 10), or at given points, NAME@v1,v2,... (T_p, Fig. 11)")
ap.add_argument("--triangle", type=float, default=0,
                help="slope of a guide triangle on the F and F_> panels: 5 = D(omega) ~ omega^4, the universal "
                     "non-phononic scaling; 3 = Debye; 0 (default) = none")
TRIANGLE = {3: "Debye", 4: r"$D \propto \omega^3$", 5: r"$D \propto \omega^4$"}
ap.add_argument("--cols", action="store_true", help="panels side by side (default: stacked in one column, as in the draft)")
ap.add_argument("--rows", action="store_true", help=argparse.SUPPRESS)          # old flag; stacking is now the default
ap.add_argument("--letters", action="store_true", help="panel letters (a), (b), ...")
a = ap.parse_args()

fl.style()
ens = []
for s in a.specs:
    f, *rest = s.split("|")
    ens.append(fl.Ensemble(f, rho=a.rho, label=rest[0] if rest else None,
                           ls=rest[1] if len(rest) > 1 else "-", reduced=not a.lj))
for e in ens:
    e.eps = fl.eps_value(a.eps, e.N)                            # per ensemble: '<c>floor' depends on N
if a.colors != "model":
    k = len(ens)
    if a.colors == "dark2light":
        base = np.array(matplotlib.colors.to_rgb(ens[0].color))
        cols = [tuple(1 - f * (1 - base)) if f <= 1 else tuple(base / f) for f in np.linspace(1.6, 0.35, k)]
    elif a.colors == "blue2red":
        cols = [matplotlib.colormaps["coolwarm"](v) for v in np.linspace(0.0, 1.0, k)]
    elif a.colors == "distinct":
        cols = [fl.DARK2[i % len(fl.DARK2)] for i in range(k)]
    else:
        cols = fl.palette(a.colors, k)
    for e, c in zip(ens, cols):
        e.color = c
panels = []
for p in a.panels.split(","):
    p = ALIASES.get(p, p)
    panels += [f"PR:{i}" for i in range(len(ens))] if p == "PReach" else [p]
wDmin, wDmax = min(e.wD for e in ens), max(e.wD for e in ens)
wmin = min(np.concatenate(e.W).min() for e in ens)              # include the lowest (rattler) modes
wmax = max(np.concatenate(e.W).max() for e in ens)
# one y axis for every F panel (as the preprint's Figs. 6, 8, 10, 11; Felix, 13 Oct): from the decade below the
# lowest plotted value (3 modes of the largest ensemble) to 0.2 (1.2 where curves reach 1: LJ axes, or F_< with --norm set)
ytop = 1.2 if (a.lj or (a.norm == "set" and "Flt" in a.panels)) else 0.2
ylim = a.ylim or (10 ** np.floor(np.log10(3 / max(e.nmodes.sum() for e in ens))), ytop)
if not a.lj:
    xlim = a.xlim or (min(6e-3, 0.7 * wmin), 0.4)
    xloc = (0.02, 0.3)
else:
    xlim = a.xlim or (min(6e-3 * wDmin, 0.7 * wmin), 1.2 * wDmax)
    xloc = (0.02 * wDmin, 0.3 * wDmax)
xg = np.logspace(np.log10(0.7 * xlim[0]), np.log10(xlim[1]), 300)
x0, x1 = a.fitx if a.fitx else (None, None)
# lowest and highest filtered (F_>) mode of each ensemble (below wcap, where a partial spectrum is still complete)
wgt = [(min(w_[y_ > e.eps].min() for w_, y_ in zip(e.W, e.Y) if (y_ > e.eps).any()),
        min(max(w_[y_ > e.eps].max() for w_, y_ in zip(e.W, e.Y) if (y_ > e.eps).any()), e.wcap)) for e in ens]
xs = 0.8 * min(lo for lo, _ in wgt)                   # lower edge of the scaled panels
# Fig. 7 (omega/omega_D, no --xlim): the whole filtered spectrum, x and y tight to the curves (Felix, 13 Oct: F_> is
# already filtered, so nothing needs cutting); --xlim restores a fixed window (0.02-0.2 before)
full7 = not a.lj and not a.xlim
xg7 = np.logspace(np.log10(min(lo for lo, _ in wgt)), np.log10(max(hi for _, hi in wgt)), 400) if full7 else xg
w = r"\omega" if a.lj else r"(\omega/\omega_D)"

# PR panels have their own x range (all modes), so they only share x with each other
fig, axes = fl.panels(len(panels), cols=a.cols, sharex=not any(p.startswith("PR") for p in panels)
                      or all(p.startswith("PR") for p in panels))
stacked = not a.cols
for ax, p in zip(axes, panels):
    if p in ("F", "Fgt", "Flt"):
        which = {"F": "all", "Fgt": "gt", "Flt": "lt"}[p]
        for k, e in enumerate(ens):
            if which == "lt" and e.n_lt(e.eps) < a.min_lt:     # a handful of modes is not a distribution
                continue
            fl.plot_F(ax, e, xg, e.eps, which, norm=a.norm, label=e.label)
            if p == "Fgt" and a.unfiltered:
                fl.plot_F(ax, e, xg, e.eps, "all", band=False, norm=a.norm, lw=1.0, ls=(0, (4, 2.5)))
            if p == "Fgt" and a.fitx:
                sl, err = fl.plot_fit(ax, e, x0, x1, e.eps)
                ax.text(0.97, 0.05 + 0.075 * (len(ens) - 1 - k), rf"$\omega^{{{sl:.2f}\pm{err:.2f}}}$",
                        color=e.color, transform=ax.transAxes, ha="right", fontsize=fl.FONT - 1)
        if which == "lt":
            few = [e for e in ens if e.n_lt(e.eps) < a.min_lt]
            if len(few) == len(ens):
                ax.set_xscale("log"); ax.set_yscale("log")
            for e in few:                                      # left out of the plot (no notes on the figures), say so here
                print(f"  F_<: {fl.plain(e.label)} left out, {e.n_lt(e.eps)} modes with PR*N - 1 <= {e.eps:.3g}")
        if p in ("F", "Fgt") and a.triangle:
            # left of the curves and spanning their height range below omega_0, so the slope reads against the data
            xr = 0.7 * min(e.w0 for e in ens)
            ys = [np.exp(np.interp(np.log(xr), np.log(ln.get_xdata()), np.log(ln.get_ydata())))
                  for ln in ax.get_lines() if len(ln.get_xdata()) > 2 and ln.get_xdata()[0] <= xr <= ln.get_xdata()[-1]]
            x1 = xr / 2.5; x0 = x1 / 2
            y0 = max(max(ys) / 2 ** a.triangle, 4 * ylim[0]) if ys else ylim[0] * (ylim[1] / ylim[0]) ** 0.35
            fl.slope_triangle(ax, x0, x1, y0, a.triangle, TRIANGLE.get(a.triangle, ""))
        ax.set_xlim(*xlim)
        ax.set_ylim(*(a.ylim_lt if (which == "lt" and a.ylim_lt) else ylim))
        ax.set_ylabel(rf"${fl.SYMBOL[which]}(\omega)$")
    elif p in ("Fgt4", "Fgt5"):
        n = int(p[-1])
        for e, (_, hi) in zip(ens, wgt):
            fl.plot_F_scaled(ax, e, xg7, n, e.eps, xmin=xs, xmax=hi if full7 else None, norm=a.norm, label=e.label)
        if full7:                                      # tight to the curves (their bands may run past the ends)
            xd = np.concatenate([ln.get_xdata() for ln in ax.get_lines()])
            yd = np.concatenate([ln.get_ydata() for ln in ax.get_lines()])
            ax.set_xlim(xd.min(), xd.max())
        else:
            ax.set_xlim(*(a.xlim or (xs, 0.5 * wDmax if a.lj else xlim[1])))
        if np.log10(ax.get_xlim()[1] / ax.get_xlim()[0]) < 2.5:
            fl.ticks125(ax.xaxis, *ax.get_xlim())
        lim = a.ylim_scaled or ((5, 50) if (not a.lj and n == 4 and not full7) else None)
        if lim:
            ax.set_ylim(*lim)
            if tuple(lim) == (5, 50):
                fl.plain_log_ticks(ax.yaxis, [5, 10, 20, 50])
        elif full7:                                    # curves top out at the left end: keep them under the letter
            lo_ = yd.min() / 1.15
            ax.set_ylim(lo_, lo_ * (yd.max() / lo_) ** (1 / 0.87 if a.letters else 1.05))
            if np.log10(ax.get_ylim()[1] / ax.get_ylim()[0]) < 2.5:
                fl.ticks125(ax.yaxis, *ax.get_ylim())
        ax.set_ylabel(rf"${fl.SYMBOL['gt']}(\omega)\,/\,{w}^{n}$")
    elif p == "loc":
        xc = np.logspace(np.log10(xloc[0]), np.log10(xloc[1]), 30)
        for e in ens:
            loc, lo, hi = e.local_exponent(xc, e.eps)
            ok = np.isfinite(loc)
            ax.semilogx(xc[ok], loc[ok], color=e.color, ls=e.ls, lw=1.4, label=e.label)
            b = ok & np.isfinite(lo)
            ax.fill_between(xc[b], lo[b], hi[b], color=e.color, alpha=0.15, lw=0)
        for v in (3, 4):
            ax.axhline(v, color=fl.GREY, lw=0.6, ls=(0, (1, 2)))
        ax.set_xlim(*xloc)
        ax.set_ylabel(r"local exponent of $D(\omega)$")
    elif p == "PR" or p.startswith("PR:"):
        sel = ens if p == "PR" else [ens[int(p[3:])]]
        for e in sel:
            ww = np.concatenate(e.W); y = np.concatenate(e.Y)
            if a.draft_style:                                  # the draft's Fig. 5
                k = draft_key(e.label)
                ax.loglog(ww, np.maximum(y, 1e-4), "o", ms=2.5, mfc="none", mew=0.5, color=fl.COLORS[k], rasterized=True)
                ax.plot([], [], "o", ms=2.5, mfc="none", mew=0.5, color=fl.COLORS[k], label=DRAFT_L[k])
            else:
                ax.loglog(ww, np.maximum(y, 1e-4), ".", ms=1.2, alpha=0.35, color=e.color, rasterized=True)
                ax.plot([], [], ".", ms=5, color=e.color, label=e.label)
        if a.draft_style:
            for v in sorted({e.eps for e in sel}):
                ax.axhline(v, color="black", lw=0.9, ls="--")
            ax.set_ylim(7e-4, 2e3)
            if p.startswith("PR:"):    # next to the letter, where low omega / high PR is empty (not on eps = 1)
                ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.07, 1.0), handletextpad=0.3)
        else:
            for v in sorted({e.eps for e in sel}):
                ax.axhline(v, color=fl.GREY, lw=0.7, ls=(0, (4, 2)))
        lo_, hi_ = a.xlim or (xlim[0], 1.2 * wmax)                   # all modes; a partial set (lowest modes
        ax.set_xlim(lo_, min(hi_, min(e.wcap for e in ens)))           # only) up to where every IS still has modes
        ax.set_ylabel(r"$PR\times N - 1$")
        if p.startswith("PR:") and not a.draft_style:
            ax.set_title(ens[int(p[3:])].label)
    else:
        sys.exit(f"unknown panel {p}")
    if not (stacked and ax is not axes[-1]):
        ax.set_xlabel(fl.xlabel(not a.lj))
    if a.letters:
        fl.letter(ax, list(axes).index(ax))
    if a.fitx and p in ("Fgt", "Fgt4", "Fgt5", "loc"):
        ax.axvspan(x0, x1, color=fl.GREY, alpha=0.06, lw=0)

# One legend per figure, where no curve goes:
# - F, F_>, F_< stacked (Figs. 6, 8, 10, 11): the F_> panel's upper left, right of its letter. F_> starts low at
#   small omega, so that corner stays empty; in the F panel the curves reach the top middle (Felix, 13 Oct: the
#   legends sat on the curves in Figs. 10 and 11)
# - F_>/omega^n (Fig. 7), last panel: with the whole filtered spectrum (no --xlim) the top middle, between the high
#   left end and omega_0, since the noisy low-omega bands reach the lower left (Felix, 13 Oct, 19:55); with a fixed
#   window (0.02-0.2 before) the lower left: F_>/omega^5 is highest at the lowest omega, so that corner is empty
# - otherwise the first panel, top middle (upper left without letters)
if a.letters and "F" in panels and "Fgt" in panels:
    k, kw = panels.index("Fgt"), dict(loc="upper left", bbox_to_anchor=(0.1, 1.0))
elif a.letters and panels[-1] in ("Fgt4", "Fgt5"):
    k, kw = len(panels) - 1, dict(loc="upper center" if full7 else "lower left")
else:
    k, kw = 0, dict(loc="upper center" if a.letters else "upper left")
if not a.no_legend and not panels[k].startswith("PR:"):
    axes[k].legend(frameon=False, **kw)

fl.mark_w0(axes, ens)
if a.draft_style:                                      # one black omega_0 line per panel (its own ensemble's)
    from matplotlib.colors import same_color
    for ax, p in zip(axes, panels):
        vl = [ln for ln in ax.get_lines()
              if np.size(ln.get_xdata()) == 2 and np.ptp(np.asarray(ln.get_xdata(), float)) == 0]
        own = [ln for ln in vl if p.startswith("PR:") and same_color(ln.get_color(), ens[int(p[3:])].color)]
        for ln in vl:
            if own and ln not in own:
                ln.remove()
            else:
                ln.set_color("black")
fl.clean(axes)
fl.tight(fig)
if a.draft_style:
    fig.subplots_adjust(hspace=0)
fig.savefig(a.out, dpi=300)

u = "w (LJ)" if a.lj else "w/wD"
epsv = sorted({(e.N, e.eps) for e in ens})
eps_txt = f"{float(a.eps):g}" if "floor" not in str(a.eps) else f"{a.eps} (" + ", ".join(f"N = {n}: {v:.3g}" for n, v in epsv) + ")"
print(f"eps = {eps_txt}; frequencies in {u}; F, F_>, F_< divided by "
      f"{'all non-zero modes (preprint figures)' if a.norm == 'all' else 'their own sets'}; F panels y {ylim[0]:g} to {ylim[1]:g}")
print(f"{'ensemble':30s} {'N':>6s} {'n_IS':>5s} {'omega_D':>8s} {'omega_0':>8s} {'w0/wD':>7s} "
      f"{'n in F_<':>8s} {'f_<':>8s} {'saddles':>8s}" + (f" {'F_> exp':>12s} {'D exp':>5s}" if a.fitx else ""))
for e in ens:
    line = (f"{fl.plain(e.label)[:30]:30s} {e.N:6d} {e.n:5d} {e.wD:8.3f} {e.omega0:8.4f} "
            f"{e.omega0 / e.wD:7.4f} {e.n_lt(e.eps):8d} {e.f_lt(e.eps):8.2e} "
            f"{(str(e.n_saddles) + ' out') if e.saddles_known else '?':>8s}")
    if a.fitx:
        sl, err = e.fit(x0, x1, e.eps)
        line += f" {sl:6.2f}±{err:4.2f} {sl - 1:5.2f}"
        if x1 > e.w0:
            line += "   (window reaches omega_0)"
    print(line)
