"""Command line interface, mirroring the original programs.

  python -m dynamics times NTW DELTATW NTAU TAUMAX TIMES_FILE [--legacy]
      writes the LAMMPS step list and prints the required run length (MD steps)
  python -m dynamics fs  NTW DELTATW NTAU TAUMAX DT DUMP [--q0 7.2] [--dq 0.1] [--select all]
                                                         [--legacy] [--no-com] [--out PREFIX]
      writes PREFIX.fs.av / .fs.beg / .fs.end / .fs.iso and prints tau_alpha and the aging check
  python -m dynamics msd NTW DELTATW NTAU TAUMAX DT DUMP [--select all] [--legacy] [--no-com]
      writes PREFIX.msd
"""
import argparse
import sys
from . import TimeGrid, read_dump, compute_fs, compute_msd, aging_check, write_legacy, backend_name


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m dynamics", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("times", "fs", "msd"):
        p = sub.add_parser(name)
        for a in ("ntw", "deltatw", "ntau", "taumax"):
            p.add_argument(a, type=int)
        if name == "times":
            p.add_argument("timesfile")
        else:
            p.add_argument("dt", type=float)
            p.add_argument("dump")
            p.add_argument("--select", default="all", help="all | type:K | q:LO:HI")
            p.add_argument("--no-com", action="store_true")
            p.add_argument("--out", default=None)
        if name == "fs":
            p.add_argument("--q0", type=float, default=7.2)
            p.add_argument("--dq", type=float, default=0.1)
            p.add_argument("--qset", default="lattice", choices=("lattice", "legacy"))
        p.add_argument("--legacy", action="store_true",
                       help="reproduce the original 'times' grid exactly (for dumps made with it)")
    a = ap.parse_args(argv)
    grid = TimeGrid.log(a.ntw, a.deltatw, a.ntau, a.taumax, legacy=a.legacy)
    if a.cmd == "times":
        print(grid.write_lammps_times(a.timesfile))
        return 0
    traj = read_dump(a.dump)
    out = a.out or a.dump
    if a.cmd == "fs":
        r = compute_fs(traj, grid, a.dt, q0=a.q0, dq=a.dq, select=a.select, remove_com=not a.no_com,
                       qset=a.qset)
        write_legacy(out, fs=r)
        chk = aging_check(r)
        print(f"backend={backend_name()} nq={r.nq} <|q|>={r.meta['qmean']:.3f} nsel={r.nsel:.0f} "
              f"missing_frames={r.meta['missing_frames']} tau_alpha={r.tau_alpha():.4g} "
              f"tau_beg={chk['tau_beg']:.4g} tau_end={chk['tau_end']:.4g} aging_ok={chk['passed']} "
              f"decorrelated={chk['decorrelated']}")
    else:
        r = compute_msd(traj, grid, a.dt, select=a.select, remove_com=not a.no_com)
        write_legacy(out, msd=r)
        print(f"backend={backend_name()} missing_frames={r.meta['missing_frames']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
