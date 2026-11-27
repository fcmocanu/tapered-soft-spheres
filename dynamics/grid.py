"""Time grids for dynamical correlation functions (C. Scalliet's protocol).

ntw time origins t_w = 0, deltatw, ..., (ntw-1) deltatw and log-spaced lags
tau_j = int(taumax**(j/ntau)) (duplicates removed), everything in MD steps. Frames must be
saved at every t_w and every t_w + tau_j not beyond the last origin + taumax.
"""
from dataclasses import dataclass
import numpy as np
from . import _backend


@dataclass
class TimeGrid:
    tw: np.ndarray        # origins, MD steps (relative to the first frame)
    tau: np.ndarray       # lags, MD steps

    @classmethod
    def log(cls, ntw, deltatw, ntau, taumax, legacy=False):
        """Grid identical to the original `times` program when legacy=True."""
        tw, tau, _ = _backend.times(ntw, deltatw, ntau, taumax, legacy)
        return cls(np.asarray(tw, np.int64), np.asarray(tau, np.int64))

    @classmethod
    def from_frames(cls, steps, origin_every, lags_in_frames):
        """Grid for an existing, uniformly dumped trajectory: origins every `origin_every`
        frames and the given lags (in frames)."""
        steps = np.asarray(steps, np.int64)
        d = steps[1] - steps[0]
        lags = np.unique(np.asarray(lags_in_frames, np.int64))
        last = steps[-1] - steps[0] - lags.max() * d
        tw = np.arange(0, max(last, 0) + 1, origin_every * d, dtype=np.int64)
        return cls(tw, lags * d)

    @property
    def save_steps(self):
        s = np.unique(np.concatenate([self.tw] + [self.tw + t for t in self.tau]))
        return s[s <= self.tw[-1] + self.tau[-1]]

    @property
    def run_steps(self):
        return int(self.tw[-1] + self.tau[-1])

    def write_lammps_times(self, filename):
        """Step list for `variable s1 file` + `variable s equal next(s1)` +
        `dump_modify ... every v_s first yes` (step 0 omitted, dummy last entry appended,
        as in the original createtimes)."""
        s = self.save_steps
        s = s[s > 0]
        with open(filename, "w") as fh:
            fh.write("\n".join(str(int(v)) for v in s) + f"\n{int(s[-1]) + 1}\n")
        return self.run_steps

    def lammps_snippet(self, timesfile="times.dat", dumpfile="traj.dump", cols="id type q xu yu zu"):
        return (f"variable        s1 file {timesfile}\n"
                f"variable        s equal next(s1)\n"
                f"dump            dyn all custom 1 {dumpfile} {cols}\n"
                f"dump_modify     dyn sort id every v_s first yes format float %.15g\n"
                f"run             {self.run_steps}\n")

    def index_tables(self, steps):
        """0-based frame indices of each origin and of each origin + lag (-1 if absent)."""
        steps = np.asarray(steps, np.int64)
        idx = {int(s): i for i, s in enumerate(steps)}
        s0 = int(steps[0])
        try:
            iorig = np.array([idx[s0 + int(t)] for t in self.tw], np.int32)
        except KeyError as e:
            raise ValueError(f"origin frame at step {e} is missing from the trajectory") from None
        ilag = np.full((len(self.tw), len(self.tau)), -1, np.int32)
        for o, t in enumerate(self.tw):
            for l, u in enumerate(self.tau):
                ilag[o, l] = idx.get(s0 + int(t + u), -1)
        return iorig, ilag
