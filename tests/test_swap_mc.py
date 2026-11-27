"""Independent Python swap-MC on the frozen configuration; compare <PE> with LAMMPS."""
import sys, numpy as np
sys.path.insert(0,'../../tools')
from potential import pair, sigma_ij, XCUT
from scipy.spatial import cKDTree
lines=open('frozen.data').read().split('Atoms')[1].split('\n')
L=float(open('frozen.data').read().split('xlo')[0].split()[-1])
a=np.array([l.split()[:6] for l in lines[2:] if len(l.split())>=6],float)
a=a[np.argsort(a[:,0])]; q=a[:,2].copy(); x=a[:,3:6]%L; N=len(q)
T=0.3; beta=1/T
pr=cKDTree(x,boxsize=L).query_pairs(XCUT*q.max()+0.01,output_type='ndarray')
nb=[[] for _ in range(N)]; rr=[[] for _ in range(N)]
d=x[pr[:,0]]-x[pr[:,1]]; d-=L*np.round(d/L); r=np.linalg.norm(d,axis=1)
for (i,j),rij in zip(pr,r): nb[i].append(j); rr[i].append(rij); nb[j].append(i); rr[j].append(rij)
nb=[np.array(v) for v in nb]; rr=[np.array(v) for v in rr]
def Eloc(i): return pair('m2',rr[i],sigma_ij(q[i],q[nb[i]]))[0].sum()
def Etot():
    return pair('m2',r,sigma_ij(q[pr[:,0]],q[pr[:,1]]))[0].sum()/N
rng=np.random.default_rng(1); E=[]; acc=0
nblock=int(sys.argv[1]) if len(sys.argv)>1 else 1500
for blk in range(nblock):
    for _ in range(500):
        i,j=rng.integers(N,size=2)
        if i==j: continue
        e0=Eloc(i)+Eloc(j); q[i],q[j]=q[j],q[i]; e1=Eloc(i)+Eloc(j)
        if rng.random()<np.exp(-beta*(e1-e0)): acc+=1
        else: q[i],q[j]=q[j],q[i]
    if blk%50==49: E.append(Etot())
E=np.array(E); n0=len(E)//4
print(f'python MC: <PE/N>={E[n0:].mean():.5f} +- {E[n0:].std()/np.sqrt(len(E[n0:])/2):.5f}  acc={acc/(500*nblock):.3f}')
l=np.loadtxt('swap_lmp.txt'); l=l[len(l)//4:]
print(f'LAMMPS   : <PE/N>={l[:,1].mean():.5f} +- {l[:,1].std()/np.sqrt(len(l)/4):.5f}  acc={l[-1,3]/l[-1,2]:.3f}')
