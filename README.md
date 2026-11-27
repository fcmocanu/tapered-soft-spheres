# Tapered polydisperse soft spheres: code and figures

Code for *On non-phononic modes and glassy dynamics*, F. C. Mocanu, D. Khomenko, M. Paoluzzi, G. Ruocco,
W. Schirmacher, G. Szamel, F. Zamponi, arXiv:2609.12665 (J. Chem. Phys., submitted).

- Code: this repository; data and an archived copy of this code: Zenodo, DOI
  [10.5281/zenodo.24571887](https://doi.org/10.5281/zenodo.24571887) (the ensemble summaries behind every figure,
  the relaxation-time table, the equilibrium parents and the N = 1500 CG minima)

## Model

Continuously polydisperse soft spheres in d = 3 at number density ρ = 1, with diameters σ_i drawn as quantiles of
P(σ) ∝ σ⁻³ on [0.73, 1.62] (stored in the LAMMPS atom charge `q`), non-additive mixing
σ_ij = (σ_i+σ_j)/2 · (1 − 0.2|σ_i−σ_j|) and cutoff r_c = 1.25 σ_ij. The three pair styles share the IPL n = 12
core and differ in how they are tapered to zero at r_c (x = r/r_c, κ = 6):

| pair style | model (paper label) | V(r) |
|---|---|---|
| `lj/polysoft` | m = 2 (poly) | (σ/r)¹² + c0 + c2 (r/σ)² + c4 (r/σ)⁴ |
| `lj/msoft` | m = 2 | 1.25⁻¹² (x⁻¹² − 1) tanh(κ(1−x²)²) |
| `lj/expsoft` | m = ∞ | 1.25⁻¹² (x⁻¹² − 1) tanh(κ exp(x/(2(x−1)))) |

## Contents

```
lammps/src/  pair styles lj/polysoft, lj/msoft, lj/expsoft; fix swap/poly (diameter-swap Monte Carlo);
             min_style lbfgs                                                       (GPL-2.0, as LAMMPS)
inputs/      LAMMPS inputs: melt + swap equilibration, sampling of parents, quench, dynamics
scripts/     drivers and job lists that produced the data (run_jobs.sh runs a job list on N cores;
             run_chunk.sbatch one chunk per node on a SLURM cluster), preprint_figures.sh (all figures)
tools/       reference potential (V, V', V''), initial configurations, analytic Hessian, moduli
analysis/    ensemble summaries (is_summary.py), figure scripts, shared library figlib.py
dynamics/    F_s(q,t), MSD, chi_4 from LAMMPS dumps (Fortran kernels via f2py), based on C. Scalliet's kit
tests/       checks against the Python reference and LAMMPS
docs/analysis_api.md   using the data and functions from Python or notebooks
```

## Install

LAMMPS 22 Jul 2025 (`stable_22Jul2025`) with the EXTRA-FIX package (PHONON only for the `dynamical_matrix` check):

```
cp lammps/src/* <lammps>/src/
cd <lammps> && mkdir build && cd build
cmake ../cmake -DPKG_EXTRA-FIX=yes -DPKG_PHONON=yes && make -j lmp
export LMP=<lammps>/build/lmp
```

Analysis (Python 3.11):

```
conda env create -f environment.yml && conda activate pss
pip install -e .
SETUPTOOLS_USE_DISTUTILS=stdlib make -C dynamics
```

## Reproducing the figures from the deposited data

Download `data_v1.tar` (and `configs.tar` for the particle positions) from the Zenodo record and unpack them in the
repository root (`tar xf data_v1.tar`); they create `data/`:

```
data/cg/preprint_*.npz     CG minima: the three models (N = 1500), m = ∞ size scan (N = 1500-12000)
                           and parent-temperature scan (T_p = 0.06-1.0)
data/fire/preprint_*.npz   m = ∞, N = 1500 minima from FIRE, CG, SD and L-BFGS (minimiser comparison, Fig. 8)
data/fig03.npz, data/fig03_IS.npz   g(r), S(q) of parents and minima
data/fig04_tau.txt                  relaxation times (MD and swap) for the Angell plot
data/configs/              (configs.tar) positions at N = 1500: parents_N1500_<model>.npz, the 128 equilibrium
                           parents (float32), and minima_cg_N1500_<model>.npz, the 16384 CG minima of Figs. 5-7
                           (float64); arrays x (n, N, 3) in [0, L), q (diameters), L (box lengths), files (source
                           names, e.g. qc_cg/r<k>/IS_t<j>_traj1_snap<i>.dump = quench k of parent snap<i> of run t<j>)
```
Checksums: `sha256sum -c data/SHA256SUMS` from the repository root, and `sha256sum -c SHA256SUMS` inside
`data/configs/`.

Then, from the repository root:

```
mkdir -p figures/paper_ours && cp data/fig03*.npz figures/paper_ours/
P=data/fire/preprint PS=data/cg/preprint FIG4=data/fig04_tau.txt OUT=figures/paper LJ=0 EPS=1 CROP_AT=0 \
  scripts/preprint_figures.sh figures
```

Each `preprint_<set>_<model>.npz` holds one row per minimum: `R` (columns named in `keys`: E_IS, p, K, G, ..., z,
rattlers), and per minimum the stored low-frequency modes `W` (frequencies), `PR` (participation ratios) and `W1`, as
object arrays, so read them with `np.load(f, allow_pickle=True)` (or `analysis.figlib.Ensemble(f)`).

This writes `figures/paper_ours/fig01.pdf` ... `fig11.pdf` (and a `.txt` log with the numbers behind each).

| figure | content | script | input |
|---|---|---|---|
| 1, 2 | tapering function, pair potentials and forces | `analysis/plot_potential.py` | none |
| 3 | g(r), S(q) of the parents (minima: `fig03_IS`) | `analysis/plot_fig3.py` | `fig03*.npz`, or parent snapshots |
| 4 | relaxation time τ_α vs 1/T | `analysis/angell_lines.py` | `fig04_tau.txt` (16 runs per state, mean ± SEM) |
| 5 | participation ratio vs ω/ω_D | `analysis/plot_modes.py --panels PReach` | `cg/preprint_N1500q_{poly,m2,minf}` |
| 6 | F, F_>, F_< (three models) | `analysis/plot_modes.py --panels F,Fgt,Flt` | same |
| 7 | F_>/ω⁴, F_>/ω⁵ | `analysis/plot_modes.py --panels Fgt4,Fgt5` | same |
| 8 | F, F_>, F_< for FIRE, CG, SD, L-BFGS (m = ∞) | `analysis/plot_modes.py` | `fire/preprint_N1500q_minf`, `fire/preprint_min_{cg,sd,lbfgs}_minf` |
| 9 | E_IS/N vs N (m = ∞) | `analysis/plot_eis.py` | `cg/preprint_N{1500,...,12000}*_minf` |
| 10 | F, F_>, F_< vs N (m = ∞) | `analysis/plot_modes.py` | `cg/preprint_N{3000,...,12000}scan_minf` + N = 1500 |
| 11 | F, F_>, F_< vs T_p (m = ∞) | `analysis/plot_modes.py` | `cg/preprint_Tp{0.06,...,1.0}q_N1500_minf` + T_p = 0.1 |

Mode filter: modes with PR·N − 1 > ε, ε = 1 (`EPS=1`); frequencies in units of each ensemble's Debye frequency
ω_D, from its own bulk and shear moduli; bands are 16-84 % bootstrap percentiles over parents.

## Reproducing the data

Each summary `preprint_<set>_<model>.npz` comes from LAMMPS runs and `analysis/is_summary.py`:

1. **Parents.** `scripts/make_is_ckpt.sh` melts at T = 1, equilibrates at T_p with swap Monte Carlo and writes
   128 parents per model (4 runs × 32 parents at N = 1500).
2. **Minima.** `scripts/jobs_requench.sh` writes the job list of 128 quenches per parent (fresh velocities at T_p,
   100 MD steps, then FIRE or CG, `ftol 1e-10`, at most 2·10⁵ iterations); `scripts/run_jobs.sh FILE NCORES` runs
   it (or `scripts/split_jobs.sh` + `scripts/run_chunk.sbatch` on a cluster). The size and T_p scans and the
   minimiser sets: `scripts/jobs_preprint_size.sh`, `jobs_preprint_tp.sh`, `jobs_minimisers.sh`.
3. **Summaries.** `scripts/jobs_summaries.sh` and `scripts/preprint_figures.sh summaries` (Hessian, moduli, lowest
   modes and their participation ratios per minimum).
4. **Dynamics** (Fig. 4), the same protocol at every state point: random start, swap melt at T = 1 (50 τ), swap
   equilibration at T for max(3000 τ, 20 swap τ_α); swap points then measure τ_α, MD points first run plain MD for
   at least 10 τ_α and measure τ_α in a continuation with the same settings; 16 runs per point, mean and SEM.
   `scripts/jobs_md_ladder.py` writes the MD job lines (each a `scripts/make_dyn.sh` call), `analysis/md_table.py`
   collects the τ_α table, `analysis/angell_lines.py` draws the figure.

## Validation (tests/)

| check | result |
|---|---|
| per-atom energies and forces vs `tools/potential.py` (all 3 models) | 1e-14 energy, 3e-13 force |
| NVE, dt = 0.01, T = 0.5 | no drift, fluctuations ~3e-4 per particle |
| swap MC with frozen positions vs independent Python MC (T = 0.3) | ⟨PE⟩ 0.8579(25) vs 0.8583(20); acceptance 0.164 in both |
| analytic Hessian vs LAMMPS `dynamical_matrix` | 3e-8 (LAMMPS output precision) |
| analytic moduli vs LAMMPS AQS strain steps | K and G agree to 4 decimals |

## Credits

The dynamics analysis (`dynamics/`) was written starting from Camille Scalliet's original Fortran programs for
F_s(q,t) and the MSD, used with the hybrid MD and swap Monte Carlo scheme of L. Berthier, E. Flenner,
C. J. Fullerton, C. Scalliet and M. Singh, J. Stat. Mech. (2019) 064004; the kernels were rewritten and extended
for this work (see the header of `dynamics/_dyncore.f90`).

## Licence and citation

MIT (see LICENSE), except `lammps/src/` (GPL-2.0, as LAMMPS). If you use this code or data, please cite the paper
and the Zenodo record above.
