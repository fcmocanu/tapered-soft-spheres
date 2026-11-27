"""Reader for LAMMPS custom dump files (orthorhombic boxes).

Positions are returned unwrapped: columns xu yu zu are used when present, otherwise
x y z together with image flags ix iy iz. Frames are sorted by atom id.
"""
from dataclasses import dataclass, field
import numpy as np


@dataclass
class Trajectory:
    steps: np.ndarray                 # (nf,) timesteps as written in the file
    pos: np.ndarray                   # (nf, n, 3) unwrapped positions
    box: np.ndarray                   # (nf, 3) box lengths
    ids: np.ndarray                   # (n,) atom ids (sorted)
    columns: dict = field(default_factory=dict)   # other per-atom columns, (nf, n) each

    @property
    def nframes(self):
        return len(self.steps)

    @property
    def natoms(self):
        return self.pos.shape[1]

    def frame_index(self):
        return {int(s): i for i, s in enumerate(self.steps)}


def read_dump(filename, keep=("type", "q"), max_frames=None):
    """Read a LAMMPS custom dump. `keep` lists extra per-atom columns to return if present."""
    with open(filename) as fh:
        lines = fh.read().split("\n")
    starts = [i for i, l in enumerate(lines) if l.startswith("ITEM: TIMESTEP")]
    if not starts:
        raise ValueError(f"{filename}: no 'ITEM: TIMESTEP' found")
    if max_frames:
        starts = starts[:max_frames]
    n = int(lines[starts[0] + 3])
    header = lines[starts[0] + 8]
    if not header.startswith("ITEM: ATOMS"):
        raise ValueError(f"{filename}: unexpected dump layout (triclinic boxes are not supported)")
    cols = header.split()[2:]
    ci = {c: k for k, c in enumerate(cols)}
    if "id" not in ci:
        raise ValueError("dump must contain the 'id' column")
    if all(c in ci for c in ("xu", "yu", "zu")):
        xcols, img = [ci["xu"], ci["yu"], ci["zu"]], None
    elif all(c in ci for c in ("x", "y", "z", "ix", "iy", "iz")):
        xcols, img = [ci["x"], ci["y"], ci["z"]], [ci["ix"], ci["iy"], ci["iz"]]
    else:
        raise ValueError("dump needs unwrapped coordinates: xu yu zu, or x y z with ix iy iz")
    extra = [c for c in keep if c in ci]

    nf = len(starts)
    steps = np.empty(nf, dtype=np.int64)
    pos = np.empty((nf, n, 3))
    box = np.empty((nf, 3))
    other = {c: np.empty((nf, n)) for c in extra}
    ids0 = None
    for k, s in enumerate(starts):
        steps[k] = int(lines[s + 1])
        if int(lines[s + 3]) != n:
            raise ValueError(f"frame {k}: number of atoms changed")
        if lines[s + 8].split()[2:] != cols:
            raise ValueError(f"frame {k}: column layout changed")
        b = np.array([lines[s + 5 + d].split()[:2] for d in range(3)], float)
        box[k] = b[:, 1] - b[:, 0]
        block = lines[s + 9:s + 9 + n]
        a = np.array(" ".join(block).split(), float).reshape(n, len(cols))
        a = a[np.argsort(a[:, ci["id"]], kind="stable")]
        if ids0 is None:
            ids0 = a[:, ci["id"]].astype(np.int64)
        x = a[:, xcols]
        if img is not None:
            x = x + a[:, img] * box[k]
        pos[k] = x
        for c in extra:
            other[c][k] = a[:, ci[c]]
    return Trajectory(steps=steps, pos=pos, box=box, ids=ids0, columns=other)
