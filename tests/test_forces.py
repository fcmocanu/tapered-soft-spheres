"""Compare LAMMPS per-atom energy, forces and pressure with the Python reference."""
import sys, numpy as np
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, '../tools')
from potential import pair, sigma_ij, XCUT
from scipy.spatial import cKDTree

def read_dump(fn):
    with open(fn) as f: lines = f.readlines()
    N = int(lines[3]); lo, hi = map(float, lines[5].split()); L = hi - lo
    a = np.array([l.split() for l in lines[9:9+N]], float)
    return L, a

def ref(model, L, a):
    q = a[:,1]; x = (a[:,2:5]) % L; N = len(q)
    t = cKDTree(x, boxsize=L); pr = t.query_pairs(XCUT*q.max(), output_type='ndarray')
    i, j = pr[:,0], pr[:,1]
    d = x[i]-x[j]; d -= L*np.round(d/L); r = np.linalg.norm(d, axis=1)
    s = sigma_ij(q[i], q[j]); V, d1, _ = pair(model, r, s)
    F = np.zeros((N,3)); fp = (-d1/r)[:,None]*d
    np.add.at(F, i, fp); np.add.at(F, j, -fp)
    e = np.zeros(N); np.add.at(e, i, V/2); np.add.at(e, j, V/2)
    p = N/L**3 * 0 + np.sum(-d1*r)/(3*L**3)   # virial part only
    return e, F, p

for m in ('poly','m2','minf'):
    L, a = read_dump(f'run/dump_{m}.txt')
    e, F, pvir = ref(m, L, a)
    ef = np.abs(e - a[:,8]).max(); ff = np.abs(F - a[:,5:8]).max()
    log = open(f'run/log.force_{m}').read().split('Step')[-1].split('\n')[1].split()
    press = float(log[2])   # includes kinetic part
    ke_part = None
    print(f'{m:5s}: max|e_atom diff|={ef:.2e}  max|F diff|={ff:.2e}  (max|F|={np.abs(F).max():.2f})  PE/N lmp={a[:,8].mean():.15f} ref={e.mean():.15f}')
