"""pss.dynamics: self-intermediate scattering function, MSD and equilibration checks for
LAMMPS trajectories.

Based on the Fortran dynamics-analysis kit by Camille Scalliet (originals in legacy/);
the kernels were fixed and wrapped for Python with f2py. See README.md.

    from dynamics import read_dump, TimeGrid, compute_fs, compute_msd, aging_check
    grid = TimeGrid.log(ntw=20, deltatw=2000, ntau=60, taumax=100000)
    traj = read_dump("traj.dump")
    fs = compute_fs(traj, grid, dt=0.01, q0=7.2, dq=0.1)
    print(fs.tau_alpha(), aging_check(fs))
"""
from ._backend import backend_name, HAVE_FORTRAN, qvectors
from .grid import TimeGrid
from .lammps_dump import read_dump, Trajectory
from .analysis import (compute_fs, compute_msd, tau_alpha, chi4_samples, aging_check,
                       selection_weights, write_legacy, FsResult, MsdResult)

__all__ = ["backend_name", "HAVE_FORTRAN", "qvectors", "TimeGrid", "read_dump", "Trajectory",
           "compute_fs", "compute_msd", "tau_alpha", "chi4_samples", "aging_check",
           "selection_weights", "write_legacy", "FsResult", "MsdResult"]
