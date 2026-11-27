# Using the data and analysis from notebooks

One-time, in the `pss` conda env, from the repo root:  `pip install -e .`
(editable: code changes in the repo are picked up on the next import / kernel restart).

## Where the data are

| what | file(s) | produced by |
|---|---|---|
| IS ensemble: moduli, E_IS, z, and every stored mode (ω, PR, w1) per minimum | `results/<prefix>_<model>.npz` | `scripts/paper_figures.sh summaries` (`analysis/is_summary.py`) |
|   ρ = 1, N = 1500, 128 parents, all modes (Fig. 5) | `results/rho1_N1500_{poly,m2,minf}.npz` | |
|   ρ = 1, N = 1500, 128 × 128, lowest 117 non-zero modes (ARPACK k = 120; Figs. 6, 7, exponent) | `results/rho1_N1500q_{m2,minf,poly}.npz` | `Q=1 scripts/paper_figures.sh summaries` |
|   sizes | `results/rho1_N{3000,6000}_{m2,minf}.npz` (lowest 10 % of modes) | |
|   minimisers | `results/min_{fire,cg,sd,lbfgs}_minf.npz` | |
|   parent temperatures | `results/Tp{0.06,0.08,0.2,1.0}_N1500_{m2,minf}.npz` | |
| dynamics: F_s(q,t), MSD per sample | `runs/dyn/rho<ρ>/<md|swap>/<model>/T<T>/s<k>/s.fs.av`, `s.msd` | `scripts/make_dyn.sh` |
| equilibrium snapshots (structure) | `runs/rho1.0/N1500/<model>/t*/traj1_snap*.data` | `scripts/make_is_ckpt.sh` |
| minima (configurations) | `runs/.../IS_*.dump`, `runs/.../q/r*/IS_*.dump` | |

## Functions

```python
from analysis import figlib as fl           # ensembles, spectra, exponents, dynamics loaders, style
from analysis.structure import structure    # g(r), S(q) from snapshots
from analysis.properties import properties  # model-properties table from summary npz files
from tools.potential import pair            # V, V', V'' of the three models
from tools.hessian import read_config, pairs, hessian, modes, moduli   # single configurations
import dynamics                             # F_s, MSD from LAMMPS dumps (dynamics/README.md)
```

**Ensembles** (`fl.Ensemble(path, reduced=True)`; `reduced=False` for LJ units):
- attributes: `N, rho, n` (minima), `groups` (minima per parent), `K, G, cT, cL, wD, omega0, w0`
  (ω₀ in axis units), `W` / `Y` (per minimum: frequencies in axis units, PR·N − 1), `col("epot")`
  and the other per-minimum columns (`keys`)
- `cumulative(x, eps=1, which="all"|"gt"|"lt", nboot=200)` → F, lo, hi on a grid x (paper notation
  F, F_>, F_<, all divided by the non-zero modes as in the preprint's figures, so F = F_< + F_>; `norm="set"` divides F_> and F_< by their own sets, Eq. (8) as printed; lo/hi = 16–84 % bootstrap over parents)
- `draft_exponent(top, eps=1, nskip=0, nboot=400)` → β, error, modes: the draft's procedure
  (slope of the cumulative F_> below `top`, β = slope − 1)
- `exponent_scan(fracs=(1, .8, .7, .6, .5, .4))` → the same with the upper end at f·ω₀
- `analysis/exponent_draft.py` (the Fig. 7 check in `preprint_figures.sh`): the scan at 0.5, 0.4, 0.3 ω₀ (at or below
  ω₀/2: F_>/ω⁵ bends down from there towards the first phonon, Felix 13 Oct), the local exponent at 0.1–0.7 ω₀ and
  the lowest filtered modes with their PR·N − 1
- `beta_mle(x0, x1)`, `local_exponent(xc)`: maximum-likelihood exponent in a window / sliding
- `n_lt(eps)`, `f_lt(eps)`: modes below the filter; `info()`: moduli and Debye scale
- `fl.mle_powerlaw(w, a, b)`: MLE exponent of any sample

**Dynamics**: `fl.states_from_tree("runs/dyn")` → list of dicts (model, rho, T, kind, t, F, tau,
err, nsamp, reliable); `fl.equal_tau_ratio(states, rho)` → τ, T_∞/T_2, reliable; `fl.tau_reduced`.

**Saddles**: IS with negative Hessian eigenvalues (λ < −10⁻⁸ λ_max) are (quasi-)saddles and are excluded by default everywhere (`Ensemble(..., saddles="exclude")`, `properties`, `plot_modes`, which prints the count). New summaries store `NNEG`/`LMIN`; for older ones run `python analysis/saddles.py results/X.npz --jobs 4` once (writes `results/X_saddles.npz`). Without either, the count shows as unknown.

**Properties**: `properties(["results/rho1_N1500_poly.npz", ...])` → markdown table (E_IS/N, p, K, G, G/K, p/K, ν, K', G', z, z_eff, rattlers, g(x) peak, c_T, c_L, ω_D, ω₀); `as_dict=True` → {label: {quantity: (value, error)}}. CLI: `python analysis/properties.py results/rho1_N1500_*.npz`.

**Rattlers vs N**: `python analysis/rattlers_vs_N.py <npz per N> [--x 0.02 0.05] [--eps 1 2floor] [--plot F.pdf]` → markdown tables: contact rattlers (`n_rattler`, < 4 neighbours in r_c) per 1000 particles with a + b/N fit, F_< / F_> modes below fixed ω/ω_D, F_< modes per contact rattler (3 = rattler modes stay on one particle); bands over parents.

**Stress and soft modes** (GHET test, nonaffine local moduli; Ref. [30]): `python analysis/stress_modes.py OUT MODEL 'DIR' [--nmodes 300] [--jobs 10] [--cache C [--part I/N]]` → `OUT_<model>.npz` (one dense diagonalisation per minimum, ~25 s; histograms of the bond stress |rV'| and of 1 - r/r_c, per-mode stiffness/stress split, transverse share, n_eff and weight per bond-stress quantile, nonaffine contribution per mode, local-modulus histograms and cells, fields of the first minima, parent labels). Figures and tables: `python analysis/plot_ghet.py FIGDIR OUT_m2.npz OUT_poly.npz OUT_minf.npz [--png]` and `python analysis/plot_nonaffine.py FIGDIR ...` (same files). 128 x 128 on the cluster: `scripts/jobs_stress.sh`.

**Structure**: `structure("runs/rho1.0/N1500/m2/t*/traj1_snap*.data", every=2)` → dict(r, g, q, S,
r_peak, q_peak).

**Style** (optional): `fl.style()`, `fl.COLORS`, `fl.LABELS`, `fl.clean(ax)`, `fl.mark_w0(ax, [e])`,
`fl.slope_triangle(ax, ...)`. Paper figures are drawn at print size (Felix, 13 Oct): `fl.style()` sets 9 pt Helvetica
(Arial if missing; tick labels and legends 8 pt) with fonts embedded as TrueType; `fl.panels(n)` gives n golden-ratio
panels stacked in one JCP column (`fl.COLUMN_W` = 3.37 in, `fl.GOLDEN`); `fl.letter(ax, k)` adds (a), (b), ...;
`fl.ticks125(ax.xaxis, lo, hi)` labels a one-to-two-decade log axis at 0.02, 0.05, 0.1, ... Golden ratio is the
default for every figure; Fig. 4 (Angell plot) uses width/height 1.15. Colours (Felix, 13 Oct): models in Dark2
(`fl.COLORS`, Figs. 3-8; minimisers `fl.DARK2` in order), Fig. 9 the draft's crimson violins, Fig. 10 rocket and
Fig. 11 coolwarm as in the draft (`--colors blue2red`, cool = low T_p; balance had near-black ends, Felix), rocket via
`fl.palette("rocket:0.1:0.8", k)` (needs seaborn). No guide triangle for now (Felix); `--triangle 5` draws a D ~ omega^4 one, 3 a Debye one.
Figs. 6, 10 and 11 start at omega/omega_D = 1e-3 (`--xlim 1e-3 0.4`; Felix, 13 Oct, after 3e-3 earlier that day),
so they show the step in F_< near 2.5e-3 that FIRE/SD quenches stopped by MAXITER leave (flat-cage rattlers at a common
frequency); the CG spectra sets have no step. Fig. 8 (minimisers) is not cropped at all: it shows that step, FIRE/SD
against CG/L-BFGS (Felix, 13 Oct).

## Example

```python
import numpy as np, matplotlib.pyplot as plt
from analysis import figlib as fl

e2, einf = (fl.Ensemble(f"results/rho1_N1500q_{m}.npz") for m in ("m2", "minf"))
x = np.logspace(-2.3, np.log10(0.4), 300)            # omega / omega_D
fig, ax = plt.subplots()
for e in (e2, einf):
    F, lo, hi = e.cumulative(x, eps=1, which="gt")
    ax.loglog(x, F / x**4, color=e.color, label=e.label)
    ax.fill_between(x, lo / x**4, hi / x**4, color=e.color, alpha=0.2)
    print(e.label, [(r["frac"], round(r["beta"], 2), round(r["err"], 2)) for r in e.exponent_scan()])
fl.mark_w0(ax, [e2, einf]); ax.legend()
```

The command-line scripts (`scripts/paper_figures.sh`, `analysis/plot_*.py`) use the same functions
and stay as a reference implementation of each figure.
