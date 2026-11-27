#!/usr/bin/env python3
"""Equilibration diagnostics from an in.equil run.

  - potential energy per particle vs time (thermo, block averages)
  - self-intermediate scattering function Fs(q,t) from the unwrapped dump,
    isotropic average sin(qr)/(qr), averaged over time origins in a window,
    tau_alpha defined by Fs = 1/e (paper convention)
  - swap acceptance

Usage: equil_analysis.py LOG DUMP [--q 7.0] [--tmin 0] [--tmax inf] [--png out.png]
"""
import argparse
import numpy as np


def read_thermo(log):
    rows, hdr, on = [], None, False
    for line in open(log):
        s = line.split()
        if s[:3] == ["Step", "Temp", "PotEng"]:
            hdr, on, rows = s, True, []
            continue
        if on:
            if line.startswith("Loop"):
                on = False
                continue
            try:
                rows.append([float(v) for v in s])
            except ValueError:
                pass
    return hdr, np.array(rows)


def read_dump(fn):
    frames, steps = [], []
    with open(fn) as f:
        while True:
            line = f.readline()
            if not line:
                break
            if line.startswith("ITEM: TIMESTEP"):
                steps.append(int(f.readline()))
                f.readline(); N = int(f.readline())
                box = [f.readline() for _ in range(4)]
                L = float(box[1].split()[1]) - float(box[1].split()[0])
                f.readline()
                a = np.loadtxt([f.readline() for _ in range(N)])
                frames.append(a[:, 2:5])
    return np.array(steps), np.array(frames), L


def fs_qt(X, q, dt_frame, max_lag=None, stride=1):
    nf = len(X)
    max_lag = max_lag or nf // 2
    lags = np.unique(np.round(np.logspace(0, np.log10(max_lag), 40)).astype(int))
    lags = np.concatenate([[0], lags])
    out = []
    for lag in lags:
        vals = []
        for t0 in range(0, nf - lag, stride):
            dr = np.linalg.norm(X[t0 + lag] - X[t0], axis=1)
            qr = q * dr
            vals.append(np.mean(np.where(qr > 1e-12, np.sin(qr) / np.maximum(qr, 1e-12), 1.0)))
        out.append(np.mean(vals))
    return lags * dt_frame, np.array(out)


def tau_alpha(t, F):
    below = np.where(F < np.exp(-1))[0]
    if len(below) == 0:
        return np.nan
    k = below[0]
    if k == 0:
        return t[0]
    lt0, lt1 = np.log(max(t[k - 1], 1e-12)), np.log(t[k])
    f0, f1 = F[k - 1], F[k]
    return float(np.exp(lt0 + (np.exp(-1) - f0) * (lt1 - lt0) / (f1 - f0)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("log"); ap.add_argument("dump")
    ap.add_argument("--q", type=float, default=7.0)
    ap.add_argument("--tmin", type=float, default=0.0)
    ap.add_argument("--tmax", type=float, default=np.inf)
    ap.add_argument("--dt", type=float, default=0.01)
    ap.add_argument("--png")
    a = ap.parse_args()

    hdr, th = read_thermo(a.log)
    t = th[:, 0] * a.dt
    pe = th[:, 2]
    nb = 10
    edges = np.linspace(t.min(), t.max(), nb + 1)
    print("PE/N block averages (time window: mean):")
    for k in range(nb):
        m = (t >= edges[k]) & (t < edges[k + 1])
        print(f"  [{edges[k]:7.0f},{edges[k+1]:7.0f}) : {pe[m].mean():.5f}")
    if "f_sw[1]" in hdr:
        print(f"swap acceptance = {th[-1, hdr.index('f_sw[2]')] / th[-1, hdr.index('f_sw[1]')]:.4f}")

    steps, X, L = read_dump(a.dump)
    ts = steps * a.dt
    sel = (ts >= a.tmin) & (ts <= a.tmax)
    X = X[sel]; ts = ts[sel]
    dtf = ts[1] - ts[0]
    lag_t, F = fs_qt(X, a.q, dtf, stride=max(1, len(X) // 200))
    tau = tau_alpha(lag_t, F)
    print(f"Fs(q={a.q}) over t in [{ts[0]:.0f},{ts[-1]:.0f}] ({len(X)} frames): tau_alpha = {tau:.2f} tau")
    np.savetxt(a.dump + ".fs.txt", np.c_[lag_t, F], header=f"t Fs(q={a.q})  tau_alpha={tau:.4g}")
    if a.png:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
        ax[0].plot(t, pe, lw=0.5); ax[0].set_xlabel("t"); ax[0].set_ylabel("PE/N")
        ax[1].semilogx(lag_t[1:], F[1:], "o-", ms=3); ax[1].axhline(np.exp(-1), ls=":", c="k")
        ax[1].set_xlabel("t"); ax[1].set_ylabel("Fs(q,t)")
        fig.tight_layout(); fig.savefig(a.png, dpi=130)
