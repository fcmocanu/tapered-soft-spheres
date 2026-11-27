# dynamics — Fs(q,t), MSD and equilibration checks for LAMMPS trajectories

**Provenance.** This is based on the Fortran dynamics-analysis kit written by **Camille Scalliet** (`createtimes.f90`, `computefs.f90`, `msd.f90`). The originals are kept unmodified in `legacy/` and are used as a regression reference.

The compute kernels were fixed and rewritten as a Fortran module, `_dyncore.f90`, which f2py wraps for Python. File reading, time grids and selections are done in Python. A NumPy fallback reproduces the kernels exactly when the extension is not built.

## Build

```
make -C dynamics            # Python extension _dyncore*.so (needs gfortran, numpy; OpenMP on)
make -C dynamics legacy     # optional: the original programs, for the regression tests
python3 -m pytest tests/test_dynamics.py
```

Set `PSS_DYNAMICS_NUMPY=1` to force the NumPy backend.

## Protocol (unchanged from the original)

**Time grid.** All times are in MD steps.
- Time origins: t_w = 0, Δt_w, …, (n_tw − 1)Δt_w.
- Lags: τ_j = int(τ_max^{j/n_tau}), with duplicates removed.
- Frames are dumped at every t_w and every t_w + τ_j.
- Choose Δt_w ≈ τ_α and τ_max ≳ 10 τ_α.

**Generating the dump.**

```
python3 -m dynamics times NTW DELTATW NTAU TAUMAX times.dat     # prints the run length
```

In LAMMPS (each dump needs its own `file` variable, since `next()` consumes the list):

```
variable        s1 file times.dat
variable        s equal next(s1)
dump            dyn all custom 1 traj.dump id type q xu yu zu
dump_modify     dyn sort id every v_s first yes format float %.15g
run             <printed run length>
```

`TimeGrid.lammps_snippet()` prints these lines.

## Analysis

```
python3 -m dynamics fs  NTW DELTATW NTAU TAUMAX DT traj.dump --q0 7.2 --dq 0.1 [--select q:0.7:0.9]
python3 -m dynamics msd NTW DELTATW NTAU TAUMAX DT traj.dump
```

- `fs` writes `.fs.av` (t, F_s, ⟨F_s²⟩, χ₄ as in the original), `.fs.beg`, `.fs.end` and `.fs.iso`.
- `msd` writes `.msd` (t, MSD, first- and second-half MSD, non-Gaussian parameter α₂).
- Add `--legacy` for dumps written with the original `times` program.

From Python:

```python
import dynamics as D
grid = D.TimeGrid.log(20, 2000, 60, 100000)            # or TimeGrid(tw, tau), TimeGrid.from_frames(...)
traj = D.read_dump("traj.dump")                        # unwrapped, sorted by id; keeps type and q
fs   = D.compute_fs(traj, grid, dt=0.01, q0=7.2, dq=0.1, select="all")
msd  = D.compute_msd(traj, grid, dt=0.01)
fs.tau_alpha(), D.aging_check(fs)                      # tau_alpha from first/second half of the origins
D.chi4_samples([fs_1, fs_2, ...])                      # chi4 from independent trajectories
```

- **Wavevectors** (`qset`):
  - `"lattice"` (default): reciprocal-lattice vectors 2πn/L with |q| ∈ [q0 − dq, q0 + dq], in a half space.
  - `"legacy"`: the original set of integer vectors n used directly as q. With q0 = 7.2 and dq = 0.05 this is |q| = √52 = 7.211, 16 vectors, independent of the box.
  - Both are valid for the self part: unwrapped displacements do not require q to be commensurate with the box.
- **Selection** (`select`): `"all"`, `"type:K"`, or `"q:LO:HI"`. The diameter range is evaluated at each origin, which accounts for swap moves.

## What was fixed or changed with respect to the original

| original | here |
|---|---|
| Centre-of-mass correction: after the particle loop it subtracts from `deploye(:, N+1, j)`, an out-of-bounds write, so no correction is ever applied. | Applied per frame (`remove_com=False` reproduces the original). |
| `computefs` reads `id type x y z`; `msd` reads `type x y z`. The particle filter compares that column with 1 exactly, which gives F_s = NaN when the column is the diameter `q`. | One reader. Columns are found by name in the dump header; `xu yu zu` or `x y z ix iy iz` are accepted. Selection is explicit. |
| Frames are read sequentially and assumed to match the reconstructed step list; the timestep in the file is ignored. | Frames are matched by timestep. Missing frames are counted and reported. |
| The box is parsed with `READ(box(2:LEN_TRIM(box(2))),*)`, an array slice of a 2-element string array. This only works when x_hi is written as a long string, and crashes on `0 6`. | The box is x_hi − x_lo per dimension, from the dump. |
| χ₄ = N(⟨F_s²⟩ − ⟨F_s⟩²) over (q vector, origin) pairs within one run. | Kept as `chi4_qtw`. `chi4_samples` gives χ₄ from sample-to-sample fluctuations. |
| q-vector set: integer vectors with \|n\| ≈ q0, so only √integer magnitudes are available and there are few directions; the kz = 0 plane contains both n and −n. | Available as `qset="legacy"`. The default is a reciprocal-lattice shell at any q0, with many more directions. |
| `createtimes`: the base τ_max^{1/n_tau} is computed in single precision. | Reproduced exactly with `legacy=True`; `legacy=False` uses double precision throughout. |
| O(n²) sort of the save list. | Heap sort. |
| — | Added: isotropic F_s = ⟨sin(qr)/(qr)⟩, α₂, per-lag sample counts, OpenMP. |

## Regression

On the same trajectory, with `qset="legacy"`, `remove_com=False` and the legacy grid, the new kernels reproduce the original `.fs.av` (F_s, ⟨F_s²⟩, χ₄), `.fs.beg`, `.fs.end` and `.msd` to 1e-15. They were checked on a synthetic trajectory (`tests/test_dynamics.py`) and on a LAMMPS trajectory of the m = 2 model.

The legacy time grid matches the original `times` output exactly, for 540 parameter combinations.

## Aging check

`aging_check` compares τ_α from the first and second halves of the origins. It is only meaningful when the origins are ≳ τ_α apart and each half spans several τ_α. Short or densely spaced runs give noisy halves: judge aging across independent samples.
