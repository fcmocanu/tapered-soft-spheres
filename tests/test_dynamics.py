"""Tests for pss/dynamics (run from the repo root: python3 -m pytest tests/test_dynamics.py).

Synthetic trajectories (independent Gaussian random walks) are written as LAMMPS dumps, so
no LAMMPS run is needed. Regression against the original programs (dynamics/legacy) runs
when gfortran is available (`make -C dynamics legacy`).
"""
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import dynamics as D                      # noqa: E402
from dynamics import _backend             # noqa: E402

LEG = os.path.join(ROOT, "dynamics", "legacy", "build")


def write_dump(fn, steps, pos, box, cols, types=None, q=None):
    n = pos.shape[1]
    rng = np.random.default_rng(1)
    perm = rng.permutation(n)                       # unsorted ids, like an unsorted dump
    with open(fn, "w") as fh:
        for k, s in enumerate(steps):
            fh.write(f"ITEM: TIMESTEP\n{s}\nITEM: NUMBER OF ATOMS\n{n}\nITEM: BOX BOUNDS pp pp pp\n")
            for d in range(3):
                # LAMMPS' own format; the original reader only works when xhi is a long string
                fh.write(f"{0.0:.16e} {box[d]:.16e}\n")
            fh.write("ITEM: ATOMS " + " ".join(cols) + "\n")
            for i in perm:
                x = pos[k, i]
                img = np.floor(x / box).astype(int)
                val = {"id": str(i + 1), "type": str(1 if types is None else types[i]),
                       "q": f"{(1.0 if q is None else q[i]):.15g}",
                       "xu": f"{x[0]:.15g}", "yu": f"{x[1]:.15g}", "zu": f"{x[2]:.15g}",
                       "x": f"{x[0] - img[0] * box[0]:.15g}", "y": f"{x[1] - img[1] * box[1]:.15g}",
                       "z": f"{x[2] - img[2] * box[2]:.15g}",
                       "ix": str(img[0]), "iy": str(img[1]), "iz": str(img[2])}
                fh.write(" ".join(val[c] for c in cols) + "\n")


def random_walk(steps, n=120, D0=0.02, box=6.0, seed=0):
    rng = np.random.default_rng(seed)
    steps = np.asarray(steps)
    dt = np.diff(steps, prepend=steps[0])
    inc = rng.normal(size=(len(steps), n, 3)) * np.sqrt(2 * D0 * dt)[:, None, None]
    return rng.uniform(0, box, (n, 3))[None] + np.cumsum(inc, axis=0), np.full(3, box)


@pytest.fixture(scope="module")
def legacy_case(tmp_path_factory):
    d = tmp_path_factory.mktemp("dyn")
    grid = D.TimeGrid.log(6, 400, 25, 3000, legacy=True)
    steps = grid.save_steps
    pos, box = random_walk(steps)
    fa, fb = str(d / "a.dump"), str(d / "b.dump")
    write_dump(fa, steps, pos, box, ["id", "type", "xu", "yu", "zu"])
    write_dump(fb, steps, pos, box, ["type", "xu", "yu", "zu"])
    return dict(dir=d, grid=grid, pos=pos, box=box, steps=steps, fa=fa, fb=fb)


@pytest.fixture(params=["fortran", "numpy"])
def backend(request):
    if request.param == "fortran" and _backend._f is None:
        pytest.skip("Fortran extension not built (make -C dynamics)")
    old = _backend.HAVE_FORTRAN
    _backend.HAVE_FORTRAN = request.param == "fortran"
    yield request.param
    _backend.HAVE_FORTRAN = old


def test_reader_unwraps_and_sorts(tmp_path, legacy_case):
    fn = str(tmp_path / "img.dump")
    write_dump(fn, legacy_case["steps"], legacy_case["pos"], legacy_case["box"],
               ["id", "type", "x", "y", "z", "ix", "iy", "iz"])
    tr = D.read_dump(fn)
    assert np.allclose(tr.pos, legacy_case["pos"], atol=1e-9)
    assert (tr.ids == np.arange(1, tr.natoms + 1)).all()


def test_backends_agree(legacy_case, backend):
    tr = D.read_dump(legacy_case["fa"])
    fs = D.compute_fs(tr, legacy_case["grid"], 0.01, q0=5.0, dq=0.3)
    ms = D.compute_msd(tr, legacy_case["grid"], 0.01)
    ref = np.load(legacy_case["dir"] / "ref.npy", allow_pickle=True).item() \
        if (legacy_case["dir"] / "ref.npy").exists() else None
    cur = dict(fs=fs.fs, fsiso=fs.fsiso, fsbeg=fs.fsbeg, msd=ms.msd, a2=ms.alpha2)
    if ref is None:
        np.save(legacy_case["dir"] / "ref.npy", cur, allow_pickle=True)
    else:
        for k in cur:
            assert np.allclose(cur[k], ref[k], atol=1e-12), k


def test_gaussian_limit(tmp_path, backend):
    """Independent Gaussian walks: Fs = exp(-q^2 <r^2> / 6), alpha2 = 0."""
    grid = D.TimeGrid.log(40, 50, 20, 2000)
    pos, box = random_walk(grid.save_steps, n=400, D0=0.001, seed=3)
    fn = str(tmp_path / "g.dump")
    write_dump(fn, grid.save_steps, pos, box, ["id", "type", "xu", "yu", "zu"])
    tr = D.read_dump(fn)
    fs = D.compute_fs(tr, grid, 1.0, q0=4.0, dq=0.3)
    ms = D.compute_msd(tr, grid, 1.0)
    pred = np.exp(-np.linalg.norm(D.qvectors(tr.box[0], 4.0, 0.3), axis=1).mean() ** 2 * ms.msd / 6)
    assert np.abs(fs.fs - pred).max() < 0.03
    assert np.abs(fs.fsiso - np.exp(-16 * ms.msd / 6)).max() < 0.03
    assert np.abs(ms.alpha2).max() < 0.1


def test_qvectors(backend):
    box = np.array([7.9, 8.3, 9.1])
    qv = D.qvectors(box, 7.2, 0.1)
    km = np.linalg.norm(qv, axis=1)
    assert len(qv) > 50 and km.min() >= 7.1 and km.max() <= 7.3
    n = np.rint(qv * box / (2 * np.pi))
    assert np.allclose(n * 2 * np.pi / box, qv)
    assert len({tuple(v) for v in n} & {tuple(-v) for v in n}) == 0       # half space


def test_missing_frame_detected(legacy_case):
    tr = D.read_dump(legacy_case["fa"])
    keep = np.ones(tr.nframes, bool); keep[5] = False
    tr2 = D.Trajectory(tr.steps[keep], tr.pos[keep], tr.box[keep], tr.ids,
                       {k: v[keep] for k, v in tr.columns.items()})
    r = D.compute_fs(tr2, legacy_case["grid"], 0.01, q0=5.0, dq=0.3)
    assert r.meta["missing_frames"] > 0


def test_selection_by_diameter(tmp_path, legacy_case):
    n = legacy_case["pos"].shape[1]
    q = np.where(np.arange(n) < n // 2, 0.8, 1.2)
    fn = str(tmp_path / "q.dump")
    write_dump(fn, legacy_case["steps"], legacy_case["pos"], legacy_case["box"],
               ["id", "type", "q", "xu", "yu", "zu"], q=q)
    tr = D.read_dump(fn)
    r = D.compute_fs(tr, legacy_case["grid"], 0.01, q0=5.0, dq=0.3, select="q:0.7:1.0")
    assert r.nsel == n // 2


# ---------------------------------------------------------------- regression vs the originals
needs_legacy = pytest.mark.skipif(not os.path.exists(os.path.join(LEG, "isf")),
                                  reason="legacy programs not built (make -C dynamics legacy)")


@needs_legacy
@pytest.mark.parametrize("args", [(20, 1000, 50, 10000), (5, 200, 20, 1000), (10, 3333, 80, 250000),
                                  (1, 1, 60, 1000000), (8, 500, 30, 2000)])
def test_legacy_times(tmp_path, args, backend):
    o = str(tmp_path / "o.dat"); n = str(tmp_path / "n.dat")
    run = subprocess.run([os.path.join(LEG, "times"), *map(str, args), o], capture_output=True, text=True)
    runlen = D.TimeGrid.log(*args, legacy=True).write_lammps_times(n)
    assert np.array_equal(np.loadtxt(o, int), np.loadtxt(n, int))
    assert int(run.stdout.split()[0]) == runlen


@needs_legacy
def test_legacy_isf_msd(legacy_case, backend):
    g = legacy_case["grid"]
    args = ["6", "400", "25", "3000", "0.01"]
    subprocess.run([os.path.join(LEG, "isf"), *args, legacy_case["fa"]], check=True, capture_output=True)
    subprocess.run([os.path.join(LEG, "msd"), *args, legacy_case["fb"]], check=True, capture_output=True)
    o = np.loadtxt(legacy_case["fa"] + ".fs.av")
    ob = np.loadtxt(legacy_case["fa"] + ".fs.beg")
    om = np.loadtxt(legacy_case["fb"] + ".msd")
    tr = D.read_dump(legacy_case["fa"])
    # the original applies no centre-of-mass correction and uses the integer q set
    r = D.compute_fs(tr, g, 0.01, q0=7.2, dq=0.05, qset="legacy", remove_com=False)
    m = D.compute_msd(tr, g, 0.01, remove_com=False)
    assert r.nq == 16
    assert np.allclose(r.t, o[:, 0])
    assert np.abs(r.fs - o[:, 1]).max() < 1e-10
    assert np.abs(r.fs2 - o[:, 2]).max() < 1e-10
    assert np.abs(r.chi4_qtw - o[:, 3]).max() < 1e-8
    assert np.abs(r.fsbeg - ob[:, 1]).max() < 1e-10
    assert np.abs(m.msd - om[:, 1]).max() < 1e-10
