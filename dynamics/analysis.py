"""Self-intermediate scattering function, MSD, chi4 and equilibration checks."""
from dataclasses import dataclass, field
import numpy as np
from . import _backend
from .grid import TimeGrid


# ------------------------------------------------------------------ particle selection
def selection_weights(traj, iorig, select="all"):
    """Weights (no, n) per origin. select: 'all' | 'type:K' | 'q:LO:HI' (diameter in [LO, HI)
    at the origin frame, so swap moves are handled) | boolean/float array (n,) or (no, n)."""
    no, n = len(iorig), traj.natoms
    if isinstance(select, np.ndarray):
        w = np.broadcast_to(select.astype(float), (no, n))
    elif select == "all":
        w = np.ones((no, n))
    elif select.startswith("type:"):
        t = traj.columns.get("type")
        if t is None:
            raise ValueError("selection by type needs the 'type' column in the dump")
        w = (np.rint(t[iorig]) == int(select.split(":")[1])).astype(float)
    elif select.startswith("q:"):
        q = traj.columns.get("q")
        if q is None:
            raise ValueError("selection by diameter needs the 'q' column in the dump")
        _, lo, hi = select.split(":")
        w = ((q[iorig] >= float(lo)) & (q[iorig] < float(hi))).astype(float)
    else:
        raise ValueError(f"unknown selection '{select}'")
    return np.ascontiguousarray(w)


@dataclass
class FsResult:
    t: np.ndarray            # lag times (LJ units)
    fs: np.ndarray           # <cos(q.dr)>, averaged over q vectors and origins
    fs2: np.ndarray          # average of per-(q, origin) fs squared
    fsbeg: np.ndarray        # first half of the origins
    fsend: np.ndarray        # second half of the origins
    fsiso: np.ndarray        # <sin(q r)/(q r)> at |q| = q0
    nsamp: np.ndarray        # number of origins per lag
    nsel: float              # mean number of selected particles per origin
    q0: float
    nq: int
    meta: dict = field(default_factory=dict)

    @property
    def chi4_qtw(self):
        """chi4 as in the original computefs: N (<fs^2> - <fs>^2) over (q, origin) pairs.
        Mixes q-vector anisotropy with dynamic heterogeneity; prefer chi4_samples()."""
        return self.nsel * (self.fs2 - self.fs ** 2)

    def tau_alpha(self, which="fs", level=np.exp(-1)):
        return tau_alpha(self.t, getattr(self, which), level)


@dataclass
class MsdResult:
    t: np.ndarray
    msd: np.ndarray
    msdbeg: np.ndarray
    msdend: np.ndarray
    alpha2: np.ndarray
    nsamp: np.ndarray
    meta: dict = field(default_factory=dict)


def _prepare(traj, grid, remove_com):
    if not np.allclose(traj.box, traj.box[0]):
        raise ValueError("box changes during the trajectory (NPT); not supported")
    iorig, ilag = grid.index_tables(traj.steps)
    missing = int((ilag < 0).sum())
    pos = _backend.remove_com(traj.pos) if remove_com else traj.pos
    return pos, iorig, ilag, missing


def compute_fs(traj, grid: TimeGrid, dt, q0=7.2, dq=0.1, select="all", remove_com=True,
               qiso=None, qset="lattice"):
    """Fs(q,t) on `grid` (MD steps) for a Trajectory; t = tau * dt.
    qset: 'lattice' (reciprocal-lattice shell 2 pi n/L, |q| in [q0-dq, q0+dq]),
          'legacy'  (the original computefs set of integer vectors; use dq=0.05 to reproduce it),
          or an explicit (nq, 3) array."""
    pos, iorig, ilag, missing = _prepare(traj, grid, remove_com)
    if isinstance(qset, np.ndarray):
        qv = np.asarray(qset, float)
    elif qset == "legacy":
        qv = _backend.qvectors_integer(q0, dq)
    elif qset == "lattice":
        qv = _backend.qvectors(traj.box[0], q0, dq)
    else:
        raise ValueError(f"unknown qset '{qset}'")
    if len(qv) == 0:
        raise ValueError(f"no q vectors with |q| in [{q0 - dq}, {q0 + dq}] for box {traj.box[0]}")
    w = selection_weights(traj, iorig, select)
    r = _backend.fs_self(pos, iorig, ilag, w, qv, q0 if qiso is None else qiso)
    return FsResult(t=grid.tau * dt, nsel=float(w.sum(1).mean()), q0=q0, nq=len(qv),
                    meta=dict(select=str(select), dq=dq, missing_frames=missing,
                              backend=_backend.backend_name(), qmean=float(np.linalg.norm(qv, axis=1).mean())),
                    **r)


def compute_msd(traj, grid: TimeGrid, dt, select="all", remove_com=True):
    pos, iorig, ilag, missing = _prepare(traj, grid, remove_com)
    w = selection_weights(traj, iorig, select)
    r = _backend.msd_self(pos, iorig, ilag, w)
    return MsdResult(t=grid.tau * dt, meta=dict(select=str(select), missing_frames=missing,
                                                backend=_backend.backend_name()), **r)


# ------------------------------------------------------------------ derived quantities
def tau_alpha(t, f, level=np.exp(-1)):
    """First crossing of `level`, log-linear interpolation in t. NaN if never reached."""
    t = np.asarray(t, float); f = np.asarray(f, float)
    ok = f > -1.5
    t, f = t[ok], f[ok]
    below = np.nonzero(f < level)[0]
    if len(below) == 0:
        return np.nan
    k = below[0]
    if k == 0:
        return float(t[0])
    x0, x1 = np.log(t[k - 1]), np.log(t[k])
    return float(np.exp(x0 + (level - f[k - 1]) * (x1 - x0) / (f[k] - f[k - 1])))


def chi4_samples(results):
    """chi4(t) = N_sel * Var_samples[Fs(t)] over independent trajectories (FsResult list)."""
    F = np.array([r.fs for r in results])
    n = np.mean([r.nsel for r in results])
    return n * F.var(axis=0, ddof=1)


def aging_check(res: FsResult, tol=0.1):
    """Compare tau_alpha from the first and second half of the time origins."""
    tb, te = tau_alpha(res.t, res.fsbeg), tau_alpha(res.t, res.fsend)
    rel = (te - tb) / np.nanmean([tb, te]) if np.isfinite(tb) and np.isfinite(te) else np.nan
    decorrelated = bool(np.nanmin(np.where(res.fs > -1.5, res.fs, np.nan)) < 0.05)
    return dict(tau_beg=tb, tau_end=te, rel_diff=rel, passed=bool(np.isfinite(rel) and abs(rel) < tol),
                decorrelated=decorrelated)


# ------------------------------------------------------------------ output in the original format
def write_legacy(prefix, fs: FsResult = None, msd: MsdResult = None):
    """Files as written by the original programs: <prefix>.fs.av (t, fs, fs2, chi4),
    .fs.beg, .fs.end, plus .fs.iso (t, isotropic fs, nsamp); <prefix>.msd (t, msd, msd_sel)."""
    if fs is not None:
        np.savetxt(f"{prefix}.fs.av", np.c_[fs.t, fs.fs, fs.fs2, fs.chi4_qtw],
                   header=f"t fs fs2 chi4_qtw | q0={fs.q0} nq={fs.nq} select={fs.meta['select']}")
        np.savetxt(f"{prefix}.fs.beg", np.c_[fs.t, fs.fsbeg])
        np.savetxt(f"{prefix}.fs.end", np.c_[fs.t, fs.fsend])
        np.savetxt(f"{prefix}.fs.iso", np.c_[fs.t, fs.fsiso, fs.nsamp], header="t fs_iso nsamp")
    if msd is not None:
        np.savetxt(f"{prefix}.msd", np.c_[msd.t, msd.msd, msd.msdbeg, msd.msdend, msd.alpha2],
                   header=f"t msd msd_beg msd_end alpha2 | select={msd.meta['select']}")
