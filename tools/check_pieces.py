#!/usr/bin/env python3
"""Check a production run made in restartable pieces (make_dyn.sh SEG_TAU) against the same run in one piece.

Both runs start from the same seed, so the frames of the first piece must be identical. After the first checkpoint
the thermostat noise differs, so the runs drift apart, but only slowly: the frame one step after the checkpoint
must agree to much better than one step of motion (v dt ~ 5e-3). It would not if the checkpoint lost the velocities
or the image flags. The frame steps must be the same in both runs.

Usage: python tools/check_pieces.py ONE_PIECE.dump PIECES.dump FIRST_CHECKPOINT_STEP
Exits 1 if a check fails.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dynamics import read_dump  # noqa: E402

a, b, s1 = read_dump(sys.argv[1]), read_dump(sys.argv[2]), int(sys.argv[3])
ok = True
if not np.array_equal(a.steps, b.steps):
    print(f"FAIL: frame steps differ ({len(a.steps)} vs {len(b.steps)} frames)"); sys.exit(1)
d = np.abs(a.pos - b.pos).max(axis=(1, 2))
before, after = d[a.steps <= s1].max(), d[a.steps > s1]
k = int(np.argmax(a.steps > s1))
print(f"{len(a.steps)} frames, same steps; first piece max |dx| {before:.2g}; "
      f"step {a.steps[k]} (first after the checkpoint at {s1}) {after[0]:.2g}; last frame {after[-1]:.2g}")
if before > 0:
    print("FAIL: the first piece differs from the single run"); ok = False
if after[0] > 1e-4 * (a.steps[k] - s1):
    print("FAIL: jump at the checkpoint (velocities or image flags lost?)"); ok = False
sys.exit(0 if ok else 1)
