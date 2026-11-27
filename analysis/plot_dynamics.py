#!/usr/bin/env python3
"""Relaxation dynamics of any set of state points: Fs(q,t), tau_alpha(T) and T_inf/T_2.

States come from a make_dyn.sh run folder (runs/dyn: rho<RHO>/<md|swap>/<model>/T<T>/s<k>/),
or from a table (whitespace separated, '#' comments), one line per state point:
    # model  rho   T     kind  source
    m2       1.0   0.10  swap  dyn/rho1.0/m2/T0.10/s*.fs.av     (one .fs.av per sample)
    minf     1.2   0.28  swap  scan/fs_curves.npy                (older scan dict)
kind is a free tag (swap, md); source is a glob of `python -m dynamics fs` outputs or an .npy
dict keyed "<model>_<T:.2f>". Relative paths are taken from the table's folder if needed.

Panels (--panels, comma separated):
  fs     Fs(q,t) at the temperatures --fs-T (at density --fs-rho, kind --kind)
  tau    tau_alpha vs 1/T (the paper's Angell plot, Fig. 4: MD solid, swap MC dashed);
         --reduced plots tau rho^(1/3) T^(1/2) instead, for several densities (Fig. C).
         Colour = model, marker = density; open markers: run shorter than 5 tau_alpha.
         --ref TAU draws a reference level and marks where each (model, rho) curve crosses it
  ratio  T_inf/T_2 at equal tau_alpha vs tau_alpha(m = 2), one marker per density
  ratio_rho  mean T_inf/T_2 per density vs rho (the crossing plot)
--iso R draws a horizontal reference (e.g. the isomorph prediction) in the ratio panels.

Examples
  plot_dynamics.py fig4.png runs/dyn --panels tau                            (Angell plot, Fig. 4)
  plot_dynamics.py fig4.png runs/dyn --panels tau --fit vft,parabolic        (+ fits; prints T at tau = 1e3, 1e4, 1e5)
  plot_dynamics.py rho12.png states.txt --panels fs,tau,ratio --fs-rho 1.2 --fs-T 0.22 0.28 0.34 \\
      --reduced --ref 5.30 --iso 1.154
  plot_dynamics.py figC.png states.txt --panels tau,ratio_rho --reduced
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

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("out")
ap.add_argument("table")
ap.add_argument("--panels", default="fs,tau,ratio")
ap.add_argument("--kind", default="swap", help="kind used for fs and the ratios")
ap.add_argument("--fs-rho", type=float, default=None)
ap.add_argument("--fs-T", type=float, nargs="+", default=None)
ap.add_argument("--fs-scaled", action="store_true",
                help="fs panel: plot against t/tau_alpha (shape comparison) and print a KWW stretching exponent")
ap.add_argument("--reduced", action="store_true",
                help="tau panel: tau rho^(1/3) T^(1/2) instead of tau_alpha (for several densities)")
ap.add_argument("--ref", type=float, default=None, help="reference tau_alpha (reduced with --reduced)")
ap.add_argument("--ref-label", default=r"$\rho = 1,\ T_p = 0.1$")
ap.add_argument("--iso", type=float, default=None)
ap.add_argument("--cols", action="store_true", help="panels side by side (default: stacked, as in the draft)")
ap.add_argument("--fit", default="", help="tau panel: overlay and report fits, comma separated: vft,parabolic")
ap.add_argument("--targets", type=float, nargs="+", default=[1e3, 1e4, 1e5],
                help="with --fit: report the T where each fitted curve reaches these tau (for planning)")
a = ap.parse_args()

fl.style()
S = fl.read_states(a.table)
rhos = sorted({s["rho"] for s in S})
marker = {r: fl.MARKERS[k % len(fl.MARKERS)] for k, r in enumerate(rhos)}
panels = a.panels.split(",")
fig, axes = fl.panels(len(panels), cols=a.cols, sharex=False)
report = []

for ax, p in zip(axes, panels):
    if p == "fs":
        rho = a.fs_rho if a.fs_rho is not None else rhos[-1]
        sel = [s for s in S if np.isclose(s["rho"], rho) and s["kind"] == a.kind]
        Ts = a.fs_T or sorted({s["T"] for s in sel})
        styles = [fl.LINESTYLES[k] for k in ("solid", "dashed", "dotted", "dashdot")]
        lsT = {T: styles[k % len(styles)] for k, T in enumerate(Ts)}
        for s in sel:
            if any(np.isclose(s["T"], T) for T in Ts):
                T = [T for T in Ts if np.isclose(s["T"], T)][0]
                x = s["t"] / s["tau"] if a.fs_scaled else s["t"]
                ax.semilogx(x, s["F"], color=fl.COLORS[s["model"]], ls=lsT[T], lw=1.2)
                if a.fs_scaled:
                    b, A = fl.kww_beta(s["t"], s["F"], s["tau"])
                    report.append(f"Fs {s['model']:5s} {a.kind:4s} T = {T:.3f}: tau = {s['tau']:.4g}, "
                                  f"KWW beta = {b:.3f}, plateau A = {A:.3f}")
        for m in sorted({s["model"] for s in sel}):
            ax.plot([], [], color=fl.COLORS[m], lw=1.2, label=fl.LABELS[m])
        for T in Ts:
            ax.plot([], [], color="black", ls=lsT[T], lw=1.0, label=rf"$T = {T:.2f}$")
        ax.axhline(np.exp(-1), color=fl.GREY, lw=0.6, ls=(0, (1, 2)))
        ax.set_ylim(0, 0.8 if max(s["F"][0] for s in sel) < 0.8 else 1.0)
        ax.set_xlabel(r"$t/\tau_\alpha$" if a.fs_scaled else r"$t$"); ax.set_ylabel(r"$F_s(q,t)$")
        ax.legend(frameon=False, loc="lower left")
        ax.text(0.97, 0.95, {"md": "MD", "swap": "swap MC"}.get(a.kind, a.kind), transform=ax.transAxes,
                ha="right", va="top", fontsize=fl.FONT)
        if len(rhos) > 1:
            ax.set_title(rf"$\rho = {rho:g}$")

    elif p == "tau":
        for m in ("poly", "m2", "minf"):
            for rho in rhos:
                for kind in sorted({s["kind"] for s in S}):
                    sel = sorted([s for s in S if s["model"] == m and np.isclose(s["rho"], rho)
                                  and s["kind"] == kind and np.isfinite(s["tau"])], key=lambda s: s["T"])
                    if not sel:
                        continue
                    T = np.array([s["T"] for s in sel])
                    f = fl.tau_reduced(1.0, T, rho) if a.reduced else np.ones_like(T)
                    tr = np.array([s["tau"] for s in sel]) * f
                    er = np.array([s["err"] for s in sel]) * f
                    c = fl.COLORS[m]
                    ax.plot(1 / T, tr, color=c, lw=1.0, ls=(0, (4, 2)) if kind == "swap" else "-")
                    report.append(f"{m} rho={rho:g} {kind}: {len(T)} T in [{T.min():g}, {T.max():g}], tau "
                                  f"{tr.min():.3g} .. {tr.max():.3g} ({np.log10(tr.max() / tr.min()):.1f} decades)")
                    for fk in [x for x in a.fit.split(",") if x] if len(T) >= 4 else []:
                        try:
                            ft = (fl.fit_vft if fk == "vft" else fl.fit_parabolic)(T, tr, er)
                        except Exception as exc:                     # noqa: BLE001
                            report.append(f"  {fk}: fit failed ({exc})"); continue
                        xx = np.linspace(1 / T.max() * 0.9, 1 / T.min() * 1.25, 200)
                        ax.plot(xx, ft["model"](1 / xx), color=c, lw=0.6, alpha=0.7,
                                ls=(0, (1, 1.5)) if fk == "vft" else (0, (3, 1, 1, 1)))
                        par = ", ".join(f"{k} = {ft[k]:.4g}" + (f" ± {ft['err'][k]:.2g}" if k in ft["err"] else "")
                                        for k in (("tau0", "D", "T0") if fk == "vft" else ("tau_o", "J", "T_o")))
                        tt = ", ".join(f"tau={t:g} at T={fl.T_at_tau(ft, t):.3f}" for t in a.targets)
                        report.append(f"  {ft['kind']}: {par}; {tt}")
                    for x, y, e, s in zip(1 / T, tr, er, sel):
                        ax.errorbar(x, y, yerr=e if np.isfinite(e) else None, fmt=marker[rho], ms=4,
                                    color=c, mfc=c if s["reliable"] else "white", mew=1.0, capsize=1.5)
                    if a.ref and tr.min() < a.ref < tr.max():
                        o = np.argsort(1 / T)
                        Tp = 1 / np.interp(np.log(a.ref), np.log(tr[o]), (1 / T)[o])
                        ax.axvline(1 / Tp, color=c, lw=0.7, ls=(0, (1, 2)))
                        report.append(f"{m} rho={rho:g} {kind}: {'tau_red' if a.reduced else 'tau'} = {a.ref:g} at T = {Tp:.3f}")
        for m in sorted({s["model"] for s in S}):
            ax.plot([], [], color=fl.COLORS[m], lw=1.0, label=fl.LABELS[m])
        if len(rhos) > 1:
            for rho in rhos:
                ax.plot([], [], marker[rho], color="black", label=rf"$\rho = {rho:g}$")
        if a.ref:
            ax.axhline(a.ref, color=fl.GREY, lw=0.7, ls=(0, (4, 2)))
            ax.text(0.98, a.ref * 1.1, a.ref_label, color=fl.GREY, fontsize=fl.FONT - 1, ha="right",
                    va="bottom", transform=ax.get_yaxis_transform())
        ax.set_yscale("log")
        kinds = sorted({s["kind"] for s in S})
        if len(kinds) > 1:
            for k_ in kinds:
                ax.plot([], [], color="black", lw=1.0, ls=(0, (4, 2)) if k_ == "swap" else "-",
                        label={"md": "MD", "swap": "swap MC"}.get(k_, k_))
        ax.set_xlabel(r"$1/T$")
        ax.set_ylabel(r"$\tau_\alpha\,\rho^{1/3}\,T^{1/2}$" if a.reduced else r"$\tau_\alpha$")
        ax.legend(frameon=False, loc="upper left")

    elif p in ("ratio", "ratio_rho"):
        means = []
        for rho in rhos:
            tau, rat, rel = fl.equal_tau_ratio(S, rho, a.kind)
            if not len(tau):
                continue
            means.append((rho, rat.mean(), rat.std(ddof=1) / np.sqrt(len(rat)) if len(rat) > 1 else np.nan))
            report.append(f"rho={rho:g}: T_inf/T_2 = " + ", ".join(
                f"{r:.3f} (tau {t:.1f}{'' if ok else ', open'})" for t, r, ok in zip(tau, rat, rel)))
            if p == "ratio":
                for t, r, ok in zip(tau, rat, rel):
                    ax.semilogx(t, r, marker[rho], ms=4, color=fl.INK, mfc=fl.INK if ok else "white", mew=1.0)
                if len(rhos) > 1:
                    ax.plot([], [], marker[rho], color=fl.INK, label=rf"$\rho = {rho:g}$")
        if p == "ratio":
            ax.set_xlabel(r"$\tau_\alpha$ ($m = 2$)")
            if len(rhos) > 1:
                ax.legend(frameon=False)
        else:
            r_, m_, e_ = map(np.array, zip(*means)) if means else ([], [], [])
            ax.errorbar(r_, m_, yerr=e_, fmt="o-", color=fl.INK, ms=4, capsize=1.5)
            ax.set_xlabel(r"$\rho$")
        ax.axhline(1.0, color="black", lw=0.6, ls=(0, (1, 2)))
        if a.iso:
            ax.axhline(a.iso, color=fl.GREY, lw=0.9, ls=(0, (4, 2)))
        ax.set_ylabel(r"$T_{\infty}/T_{2}$ at equal $\tau_\alpha$")
    else:
        sys.exit(f"unknown panel {p}")

fl.clean(axes)
fig.tight_layout()
fig.savefig(a.out, dpi=300)
print(f"{'model':6s} {'rho':>5s} {'T':>6s} {'kind':>5s} {'tau':>9s} {'err':>7s} {'tau_red':>8s} {'n':>3s} reliable")
for s in sorted(S, key=lambda s: (s["rho"], s["model"], s["T"])):
    print(f"{s['model']:6s} {s['rho']:5g} {s['T']:6.3f} {s['kind']:>5s} {s['tau']:9.3f} {s['err']:7.3f} "
          f"{fl.tau_reduced(s['tau'], s['T'], s['rho']):8.3f} {s['nsamp']:3d} {s['reliable']}")
for r in dict.fromkeys(report):
    print(r)
