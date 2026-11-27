"""Compute backend: the compiled Fortran kernels (_dyncore, built with f2py) when available,
otherwise equivalent NumPy implementations. Both take/return the same arrays.

Conventions: pos (nf, n, 3) C-ordered in Python; w (no, n) particle weights per origin;
qv (nq, 3); iorig (no,), ilag (no, nl) 0-based frame indices (-1 = missing).
"""
import os
import numpy as np

try:
    from ._dyncore import dyncore as _f
    HAVE_FORTRAN = os.environ.get("PSS_DYNAMICS_NUMPY", "0") != "1"
except ImportError:          # extension not built
    _f = None
    HAVE_FORTRAN = False


def backend_name():
    return "fortran" if HAVE_FORTRAN else "numpy"


# ------------------------------------------------------------------ time grid
def times(ntw, deltatw, ntau, taumax, legacy=False):
    if HAVE_FORTRAN:
        k, ns = _f.times_count(ntw, deltatw, ntau, taumax, int(legacy))
        tw, tau, s = _f.times_fill(ntw, deltatw, ntau, taumax, int(legacy), k, ns)
        return tw, tau, s
    tau = []
    t4 = float(np.float32(taumax) ** np.float32(np.float32(1.0) / np.float32(ntau)))
    t8 = float(taumax) ** (1.0 / ntau)
    for i in range(1, ntau + 1):
        v = int(t4 ** i) if legacy else int(t8 ** i + 1e-9)
        if v >= 1 and (not tau or v != tau[-1]):
            tau.append(v)
    tw = np.arange(ntw) * deltatw
    tau = np.array(tau)
    s = np.unique(np.concatenate([tw] + [tw + t for t in tau]))
    return tw, tau, s[s <= tw[-1] + tau[-1]]


# ------------------------------------------------------------------ q vectors
def qvectors(box, q0, dq):
    box = np.asarray(box, float)
    if HAVE_FORTRAN:
        nq = _f.qvec_count(box, q0, dq)
        return np.ascontiguousarray(_f.qvec_fill(box, q0, dq, nq).T) if nq else np.zeros((0, 3))
    f = 2 * np.pi / box
    m = np.ceil((q0 + dq) / f).astype(int)
    nx, ny, nz = np.meshgrid(np.arange(-m[0], m[0] + 1), np.arange(-m[1], m[1] + 1),
                             np.arange(0, m[2] + 1), indexing="ij")
    n = np.stack([nx.ravel(), ny.ravel(), nz.ravel()], 1)
    half = (n[:, 2] > 0) | ((n[:, 2] == 0) & ((n[:, 1] > 0) | ((n[:, 1] == 0) & (n[:, 0] > 0))))
    k = n[half] * f
    km = np.linalg.norm(k, axis=1)
    sel = (km >= q0 - dq) & (km <= q0 + dq)
    # same ordering as the Fortran loops (nz outer, ny, nx inner)
    order = np.lexsort((n[half][sel][:, 0], n[half][sel][:, 1], n[half][sel][:, 2]))
    return k[sel][order]


def qvectors_integer(q0, dq):
    """Original computefs set: integer vectors n (nz >= 0, all nx, ny) with |n| in
    (q0-dq, q0+dq), used directly as wavevectors (box independent)."""
    m = int(np.ceil(q0 + dq))
    r = np.arange(-m, m + 1)
    nx, ny, nz = np.meshgrid(r, r, np.arange(0, m + 1), indexing="ij")
    n = np.stack([nx.ravel(), ny.ravel(), nz.ravel()], 1).astype(float)
    km = np.linalg.norm(n, axis=1)
    return n[(km > q0 - dq) & (km < q0 + dq)]


# ------------------------------------------------------------------ kernels
def remove_com(pos):
    return pos - pos.mean(axis=1, keepdims=True)


def _fpos(pos):
    return np.asfortranarray(np.transpose(pos, (2, 1, 0)))       # (3, n, nf)


def fs_self(pos, iorig, ilag, w, qv, qiso):
    no, nl = ilag.shape
    if HAVE_FORTRAN:
        out = _f.fs_self(_fpos(pos), iorig.astype(np.int32), np.asfortranarray(ilag, np.int32),
                         np.asfortranarray(w.T), np.asfortranarray(np.asarray(qv, float).T), qiso)
        fs, fs2, fb, fe, fi, ns = out
    else:
        fs, fs2, fb, fe, fi = (np.zeros(nl) for _ in range(5))
        ns = np.zeros(nl, int)
        mid = no // 2
        for l in range(nl):
            a = a2 = ab = ae = ai = 0.0
            nb = ne = n_ = 0
            for o in range(no):
                j1 = ilag[o, l]
                ws = w[o].sum()
                if j1 < 0 or ws <= 0:
                    continue
                n_ += 1
                dr = pos[j1] - pos[iorig[o]]
                r = np.linalg.norm(dr, axis=1) * qiso
                ai += (w[o] * np.where(r > 1e-12, np.sin(r) / np.where(r > 1e-12, r, 1), 1)).sum() / ws
                c = (w[o][:, None] * np.cos(dr @ np.asarray(qv).T)).sum(0) / ws
                a += c.sum(); a2 += (c * c).sum()
                if o < mid:
                    ab += c.sum(); nb += 1
                else:
                    ae += c.sum(); ne += 1
            nq = len(qv); ns[l] = n_
            fs[l] = a / (n_ * nq) if n_ else -2
            fs2[l] = a2 / (n_ * nq) if n_ else -2
            fi[l] = ai / n_ if n_ else -2
            fb[l] = ab / (nb * nq) if nb else -2
            fe[l] = ae / (ne * nq) if ne else -2
    return dict(fs=fs, fs2=fs2, fsbeg=fb, fsend=fe, fsiso=fi, nsamp=ns)


def msd_self(pos, iorig, ilag, w):
    no, nl = ilag.shape
    if HAVE_FORTRAN:
        m, mb, me, a2, ns = _f.msd_self(_fpos(pos), iorig.astype(np.int32),
                                        np.asfortranarray(ilag, np.int32), np.asfortranarray(w.T))
    else:
        m, mb, me, a2 = (np.zeros(nl) for _ in range(4))
        ns = np.zeros(nl, int)
        mid = no // 2
        for l in range(nl):
            s2 = s4 = sb = se = 0.0
            n_ = nb = ne = 0
            for o in range(no):
                j1 = ilag[o, l]
                ws = w[o].sum()
                if j1 < 0 or ws <= 0:
                    continue
                n_ += 1
                r2 = ((pos[j1] - pos[iorig[o]]) ** 2).sum(1)
                x2 = (w[o] * r2).sum() / ws; x4 = (w[o] * r2 * r2).sum() / ws
                s2 += x2; s4 += x4
                if o < mid:
                    sb += x2; nb += 1
                else:
                    se += x2; ne += 1
            ns[l] = n_
            m[l] = s2 / n_ if n_ else -1
            a2[l] = 3 * (s4 / n_) / (5 * m[l] ** 2) - 1 if n_ and m[l] > 0 else 0
            mb[l] = sb / nb if nb else -1
            me[l] = se / ne if ne else -1
    return dict(msd=m, msdbeg=mb, msdend=me, alpha2=a2, nsamp=ns)
