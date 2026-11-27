#!/usr/bin/env python3
"""Wrap spectra computed elsewhere (e.g. the draft's original 128 x 128 data) in the
is_summary.py npz format, so plot_modes.py, exponents.py and exponent_draft.py read them.

From Python:
    from make_npz import to_npz
    to_npz("results/orig_N1500q_m2.npz", W, PR, parent, N=1500, rho=1.0, K=17.44, G=3.26, model="m2")
      W, PR    lists (one entry per minimum) of arrays of the non-zero-mode frequencies omega
               (LJ units, not omega^2) and participation ratios (0..1), same order
      parent   list of parent ids, one per minimum (the bootstrap resamples parents)
      K, G     mean bulk and shear moduli of the ensemble (stress-strain convention, as in
               is_summary: K = X(I)/9 + 2p/3, G = X(shear)); they set omega_D and omega_0.
               From the moduli.py convention: K = K' + 2p/3, G = G' - p/2.
      n_zero   zero modes removed per minimum (default 3); with a partial spectrum it fixes the
               normalisation 3N - n_zero
      epot     optional E_IS/N per minimum
"""
import numpy as np

KEYS = ["epot", "p", "K", "G", "K_alt", "G_alt", "z", "z_eff", "n_rattler"]


def to_npz(out, W, PR, parent, N, rho, K, G, model, n_zero=3, epot=None):
    n = len(W)
    assert len(PR) == n and len(parent) == n
    R = np.full((n, len(KEYS)), np.nan)
    R[:, KEYS.index("K")] = K
    R[:, KEYS.index("G")] = G
    if epot is not None:
        R[:, KEYS.index("epot")] = epot
    np.savez(out, R=R, keys=np.array(KEYS), N=N, rho=rho, model=model,
             W=np.array([np.asarray(w, float) for w in W], dtype=object),
             PR=np.array([np.asarray(p, float) for p in PR], dtype=object),
             W1=np.array([np.zeros(len(w)) for w in W], dtype=object),
             NZ=np.broadcast_to(np.asarray(n_zero), (n,)).copy(),
             parent=np.array([str(p) for p in parent]), X=np.zeros((n, 120)))
    print(f"{out}: {n} minima, {len(set(map(str, parent)))} parents, N = {N}, rho = {rho}")
