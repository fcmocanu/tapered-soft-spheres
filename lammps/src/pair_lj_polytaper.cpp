/* ----------------------------------------------------------------------
   Polydisperse tapered IPL soft spheres (lj/polysoft, lj/msoft, lj/expsoft).
   See pair_lj_polytaper.h for definitions.  Port of the original fork's
   styles to the current LAMMPS API with the following corrections only:
     - single() returns 0 (and sets fforce) beyond the cutoff, sets fforce inside
     - no use of uninitialised r2inv / overflowing exp() beyond the cutoff
     - kappa can be set with the optional pair_style keyword (default 6)
------------------------------------------------------------------------- */

#include "pair_lj_polytaper.h"

#include "atom.h"
#include "comm.h"
#include "error.h"
#include "force.h"
#include "memory.h"
#include "neigh_list.h"
#include "neighbor.h"
#include "neigh_request.h"

#include <cmath>
#include <cstring>

using namespace LAMMPS_NS;

PairLJPolyTaper::PairLJPolyTaper(LAMMPS *lmp, int m) :
    Pair(lmp), model(m), cut_global(0.0), kappa(6.0), c0(0.0), c2(0.0), c4(0.0), xcut(nullptr),
    nonadd(nullptr)
{
  writedata = 0;
  single_enable = 1;
}

PairLJPolyTaper::~PairLJPolyTaper()
{
  if (allocated) {
    memory->destroy(setflag);
    memory->destroy(cutsq);
    memory->destroy(xcut);
    memory->destroy(nonadd);
  }
}

void PairLJPolyTaper::allocate()
{
  allocated = 1;
  int n = atom->ntypes + 1;
  memory->create(setflag, n, n, "pair:setflag");
  for (int i = 0; i < n; i++)
    for (int j = 0; j < n; j++) setflag[i][j] = 0;
  memory->create(cutsq, n, n, "pair:cutsq");
  memory->create(xcut, n, n, "pair:xcut");
  memory->create(nonadd, n, n, "pair:nonadd");
}

void PairLJPolyTaper::settings(int narg, char **arg)
{
  if (narg != 1 && narg != 3) error->all(FLERR, "Illegal pair_style command: cutoff [kappa value]");
  cut_global = utils::numeric(FLERR, arg[0], false, lmp);
  if (narg == 3) {
    if (strcmp(arg[1], "kappa") != 0) error->all(FLERR, "Unknown pair_style keyword {}", arg[1]);
    kappa = utils::numeric(FLERR, arg[2], false, lmp);
  }
}

void PairLJPolyTaper::coeff(int narg, char **arg)
{
  if (narg != 7) error->all(FLERR, "Pair coeff: typei typej eps sigma rcut xcut non_add");
  if (!allocated) allocate();
  int ilo, ihi, jlo, jhi;
  utils::bounds(FLERR, arg[0], 1, atom->ntypes, ilo, ihi, error);
  utils::bounds(FLERR, arg[1], 1, atom->ntypes, jlo, jhi, error);
  double xcut_one = utils::numeric(FLERR, arg[5], false, lmp);
  double nonadd_one = utils::numeric(FLERR, arg[6], false, lmp);

  // NBC polynomial coefficients (V, V', V'' vanish at xcut), as in the original
  double t = 1.0 / xcut_one;
  c0 = -28.0 * pow(t, 12.0);
  c2 = 48.0 * pow(t, 14.0);
  c4 = -21.0 * pow(t, 16.0);

  int count = 0;
  for (int i = ilo; i <= ihi; i++)
    for (int j = MAX(jlo, i); j <= jhi; j++) {
      xcut[i][j] = xcut_one;
      nonadd[i][j] = nonadd_one;
      setflag[i][j] = 1;
      count++;
    }
  if (count == 0) error->all(FLERR, "Incorrect args for pair coefficients");
}

void PairLJPolyTaper::init_style()
{
  if (!atom->q_flag) error->all(FLERR, "Pair style {} requires atom attribute q (diameters)", force->pair_style);
  // full list for the swap fix, half list (derived) for forces
  neighbor->add_request(this, NeighConst::REQ_FULL)->set_id(1);
  neighbor->add_request(this)->set_id(2);
}

void PairLJPolyTaper::init_list(int id, NeighList *ptr)
{
  if (id == 1) listfull = ptr;
  else if (id == 2) listhalf = ptr;
}

double PairLJPolyTaper::init_one(int i, int j)
{
  if (setflag[i][j] == 0) error->all(FLERR, "All pair coeffs are not set");
  xcut[j][i] = xcut[i][j];
  nonadd[j][i] = nonadd[i][j];
  return cut_global;
}

/* ---------------------------------------------------------------------- */

int PairLJPolyTaper::eval(double rsq, double qi, double qj, int itype, int jtype, double &e,
                          double &fpair) const
{
  const double s = 0.5 * (qi + qj) * (1.0 - nonadd[itype][jtype] * fabs(qi - qj));
  const double xc = xcut[itype][jtype];
  const double rc2 = xc * xc * s * s;
  if (rsq >= rc2) {
    e = 0.0;
    fpair = 0.0;
    return 0;
  }
  const double sig2 = s * s;

  if (model == 0) {
    const double sr2 = sig2 / rsq;
    const double sr12 = sr2 * sr2 * sr2 * sr2 * sr2 * sr2;
    const double u = rsq / sig2;
    e = sr12 + c0 + c2 * u + c4 * u * u;
    fpair = (12.0 * sr12 - 2.0 * c2 * u - 4.0 * c4 * u * u) / rsq;
    return 1;
  }

  // tapered models, written in x2 = (r/rc)^2 ; A = (sigma/rc)^12 = xcut^-12
  const double x2 = rsq / rc2;
  const double ix2 = 1.0 / x2;
  const double ix12 = ix2 * ix2 * ix2 * ix2 * ix2 * ix2;
  const double ixc2 = 1.0 / (xc * xc);
  const double A = ixc2 * ixc2 * ixc2 * ixc2 * ixc2 * ixc2;
  const double base = ix12 - 1.0;    // phi(x) - phi(1)
  double T, dT_dx2;
  if (model == 1) {
    const double w = 1.0 - x2;
    T = w * w;
    dT_dx2 = -2.0 * w;
  } else {
    const double x = sqrt(x2);
    const double xm1 = x - 1.0;
    T = exp(0.5 * x / xm1);
    // dT/dx = -T / (2 (x-1)^2) ; dx/dx2 = 1/(2x)
    dT_dx2 = -T / (2.0 * xm1 * xm1) / (2.0 * x);
  }
  const double th = tanh(kappa * T);
  const double ch = cosh(kappa * T);
  const double sech2 = 1.0 / (ch * ch);
  e = A * base * th;
  // dV/dx2 = A [ -6 x^-14 th + base * kappa sech2 dT/dx2 ]
  const double dV_dx2 = A * (-6.0 * ix12 * ix2 * th + base * kappa * sech2 * dT_dx2);
  // fpair = -(dV/dr)/r = -(dV/dx2)(2/rc2)
  fpair = -2.0 * dV_dx2 / rc2;
  return 1;
}

void PairLJPolyTaper::compute(int eflag, int vflag)
{
  double evdwl = 0.0, fpair;
  ev_init(eflag, vflag);

  double **x = atom->x;
  double **f = atom->f;
  double *q = atom->q;
  int *type = atom->type;
  int nlocal = atom->nlocal;
  int newton_pair = force->newton_pair;

  int inum = listhalf->inum;
  int *ilist = listhalf->ilist;
  int *numneigh = listhalf->numneigh;
  int **firstneigh = listhalf->firstneigh;

  for (int ii = 0; ii < inum; ii++) {
    int i = ilist[ii];
    const double xtmp = x[i][0], ytmp = x[i][1], ztmp = x[i][2];
    const int itype = type[i];
    int *jlist = firstneigh[i];
    int jnum = numneigh[i];
    for (int jj = 0; jj < jnum; jj++) {
      int j = jlist[jj] & NEIGHMASK;
      const double delx = xtmp - x[j][0];
      const double dely = ytmp - x[j][1];
      const double delz = ztmp - x[j][2];
      const double rsq = delx * delx + dely * dely + delz * delz;
      const int jtype = type[j];
      if (rsq >= cutsq[itype][jtype]) continue;
      if (!eval(rsq, q[i], q[j], itype, jtype, evdwl, fpair)) continue;
      f[i][0] += delx * fpair;
      f[i][1] += dely * fpair;
      f[i][2] += delz * fpair;
      if (newton_pair || j < nlocal) {
        f[j][0] -= delx * fpair;
        f[j][1] -= dely * fpair;
        f[j][2] -= delz * fpair;
      }
      if (evflag) ev_tally(i, j, nlocal, newton_pair, evdwl, 0.0, fpair, delx, dely, delz);
    }
  }
  if (vflag_fdotr) virial_fdotr_compute();
}

double PairLJPolyTaper::single(int i, int j, int itype, int jtype, double rsq, double, double,
                               double &fforce)
{
  double e, fp;
  double *q = atom->q;
  if (rsq >= cutsq[itype][jtype] || !eval(rsq, q[i], q[j], itype, jtype, e, fp)) {
    fforce = 0.0;
    return 0.0;
  }
  fforce = fp;
  return e;
}
