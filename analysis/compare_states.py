#!/usr/bin/env python3
"""Side-by-side comparison of two IS ensembles (e.g. rho=1 and rho=1.2) for m2 and minf,
from is_summary.py npz files plus the IS dumps (for contact-shell statistics).
Usage: compare_states.py LABEL1:npzprefix1:isdir1 LABEL2:npzprefix2:isdir2
  npzprefix -> <prefix>_m2.npz, <prefix>_minf.npz ; isdir -> <isdir>/m2, <isdir>/minf"""
import sys, glob, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
from hessian import read_config, pairs

def boot(f, arrs, nb=1000, rng=np.random.default_rng(0)):
    n = len(arrs[0]); v = [f(*[a[i] for a in arrs]) for i in (rng.integers(n, size=n) for _ in range(nb))]
    return f(*arrs), np.std(v)

out = {}
for spec in sys.argv[1:]:
    lab, pre, isdir = spec.split(":")
    for m in ("m2", "minf"):
        d = np.load(f"{pre}_{m}.npz", allow_pickle=True); R = d["R"].astype(float); k = list(d["keys"]); N = int(d["N"])
        col = lambda s: R[:, k.index(s)]
        K, G, p = col("K"), col("G"), col("p")
        f0 = sorted(glob.glob(f"{isdir}/{m}/IS_*.dump"))[0]
        rho = N / read_config(f0)[2] ** 3
        r = dict(rho=rho, N=N, n=len(R))
        for s in ("epot", "p", "K", "G", "z", "z_eff"):
            r[s] = (col(s).mean(), col(s).std(ddof=1) / np.sqrt(len(R)))
        r["G/K"] = boot(lambda a, b: a.mean() / b.mean(), [G, K])
        r["p/K"] = boot(lambda a, b: a.mean() / b.mean(), [p, K])
        cT = np.sqrt(G.mean() / rho); cL = np.sqrt((K.mean() + 4 * G.mean() / 3) / rho)
        cD = (3 / (1 / cL ** 3 + 2 / cT ** 3)) ** (1 / 3); wD = cD * (6 * np.pi ** 2 * rho) ** (1 / 3)
        L = (N / rho) ** (1 / 3); w0 = 2 * np.pi * cT / L
        r.update(cT=cT, cL=cL, wD=wD, w0=w0)
        # contact statistics on up to 32 IS
        fr = []; vir = []; born = []; pka = []; pk = []
        for fn in sorted(glob.glob(f"{isdir}/{m}/IS_*.dump"))[:32]:
            x, q, Lb = read_config(fn); P = pairs(x, q, Lb, m)
            xx = P["r"] / (1.25 * P["s"]); hi = xx > 0.95
            v = -P["r"] * P["V1"]; b = P["r"] ** 2 * P["V2"]; Vol = Lb ** 3
            fr.append(hi.mean()); vir.append(v[hi].sum() / v.sum()); born.append(b[hi].sum() / b.sum())
            pp = v.sum() / (3 * Vol); pka.append(pp / (b.sum() / (9 * Vol) + 2 * pp / 3))
        r.update(frac95=np.mean(fr), vir95=np.mean(vir), born95=np.mean(born), pK_aff=np.mean(pka))
        ctr = np.linspace(0.4, 1.0, 121); ctr = 0.5 * (ctr[1:] + ctr[:-1]); r["gx_peak"] = ctr[np.argmax(d["X"].sum(0))]
        # filtered spectra
        W = [w.astype(float) for w in d["W"]]; Y = [y.astype(float) * N - 1 for y in d["PR"]]
        w = np.concatenate(W); y = np.concatenate(Y); tot = len(w)
        for eps in (0.1, 1.0, 3.0):
            ws = np.sort(w[y > eps]); F = np.arange(1, len(ws) + 1) / tot
            xr = ws / wD
            s = (xr > 0.0375) & (xr < 0.075)
            plateau = np.mean(F[s] / xr[s] ** 4) if s.sum() > 5 else np.nan
            s2 = (ws > 0.3 * wD / 8.0) & (ws < 0.6 * wD / 8.0)
            slope = np.polyfit(np.log(ws[s]), np.log(F[s]), 1)[0] if s.sum() > 5 else np.nan
            r[f"eps{eps:g}"] = dict(removed=int((y <= eps).sum()), plateau=plateau, slope=slope, nfit=int(s.sum()))
        out[(lab, m)] = r

labs = []
[labs.append(l) for (l, _) in out if l not in labs]
cols = [(l, m) for l in labs for m in ("m2", "minf")]
def row(name, f):
    print(f"| {name} | " + " | ".join(f(out[c]) for c in cols) + " |")
print("| quantity | " + " | ".join(f"{l}, {'m = 2' if m == 'm2' else 'm = ∞'}" for l, m in cols) + " |")
print("|---|" + "---|" * len(cols))
row("ρ, N, #IS", lambda r: f"{r['rho']:.2f}, {r['N']}, {r['n']}")
for s, nm in (("epot", "E_IS/N"), ("p", "p"), ("K", "K"), ("G", "G")):
    row(nm, lambda r, s=s: f"{r[s][0]:.3f} ± {r[s][1]:.3f}")
row("G/K", lambda r: f"{r['G/K'][0]:.3f} ± {r['G/K'][1]:.3f}")
row("p/K (relaxed)", lambda r: f"{r['p/K'][0]:.3f}")
row("p/K (affine)", lambda r: f"{r['pK_aff']:.3f}")
row("z / z_eff", lambda r: f"{r['z'][0]:.2f} / {r['z_eff'][0]:.2f}")
row("g(x) first peak", lambda r: f"{r['gx_peak']:.3f}")
row("contacts x>0.95: fraction / virial / Born", lambda r: f"{100*r['frac95']:.1f}% / {100*r['vir95']:.2f}% / {100*r['born95']:.2f}%")
row("c_T, c_L", lambda r: f"{r['cT']:.3f}, {r['cL']:.3f}")
row("ω_D, ω_0 (ω_0/ω_D)", lambda r: f"{r['wD']:.2f}, {r['w0']:.3f} ({r['w0']/r['wD']:.3f})")
for eps in (0.1, 1.0, 3.0):
    row(f"PR·N−1>{eps:g}: removed", lambda r, e=eps: f"{r[f'eps{e:g}']['removed']}")
    row(f"PR·N−1>{eps:g}: F/(ω/ω_D)⁴, ω/ω_D∈[0.0375,0.075]", lambda r, e=eps: f"{r[f'eps{e:g}']['plateau']:.1f}")
    row(f"PR·N−1>{eps:g}: slope in same window (#modes)", lambda r, e=eps: f"{r[f'eps{e:g}']['slope']:.2f} ({r[f'eps{e:g}']['nfit']})")
np.save("compare_states.npy", {f"{l}|{m}": v for (l, m), v in out.items()}, allow_pickle=True)
