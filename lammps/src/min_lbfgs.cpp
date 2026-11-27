/* ----------------------------------------------------------------------
   min_style lbfgs (pss): a port of tools/quench_lbfgs.py, the L-BFGS used for the minimiser comparison
   (paper Fig. 8), so that the same algorithm runs at LAMMPS speed.

   Direction: L-BFGS two-loop recursion over the last m steps (min_modify lbfgs/memory m, default 20),
   initial inverse Hessian (s.y)/(y.y) of the newest pair, 1e-2 with no history. Only pairs with s.y > 0
   are kept. If the direction is not downhill the history is cleared and the step follows the force
   (h = 1e-2 f).

   Step length: the quadratic line search of LAMMPS (linemin_quadratic in min_linesearch.cpp, the
   default of min_style cg/sd) with the one change of quench_lbfgs.py: the first trial step is
   min(1, dmax / max|h_i|) as in LAMMPS, but the secant (quadratic) step is accepted up to
   dmax / max|h_i| rather than 1, because for L-BFGS the minimum along h sits near alpha = 1.
   As in quench_lbfgs.py, if the secant step is rejected and the backtracking test then accepts the
   trial step, the configuration at the trial step is returned (one extra force evaluation here);
   energies in the tests (EMACH) are total energies, whatever thermo_modify norm says.

   A failed line search clears the history and the next iteration follows the force; a second failure
   in a row (or a failure with no history) stops the run, as a failed line search stops LAMMPS.
   Stopping criteria as for the other LAMMPS minimisers: ftol (min_modify norm, default the 2-norm of
   the total force vector), etol, maxiter, maxeval, timer timeout. Only atomic coordinates are
   minimised (no fix box/relax or other extra degrees of freedom).
------------------------------------------------------------------------- */

#include "min_lbfgs.h"

#include "atom.h"
#include "error.h"
#include "fix_minimize.h"
#include "output.h"
#include "thermo.h"
#include "timer.h"
#include "update.h"
#include "utils.h"

#include <cmath>
#include <cstring>

using namespace LAMMPS_NS;

// as in min_linesearch.cpp
static constexpr double ALPHA_REDUCE = 0.5;
static constexpr double BACKTRACK_SLOPE = 0.4;
static constexpr double QUADRATIC_TOL = 0.1;
static constexpr double EMACH = 1.0e-8;
static constexpr double EPS_QUAD = 1.0e-28;
// as in min_cg.cpp
static constexpr double EPS_ENERGY = 1.0e-8;
// quench_lbfgs.py
static constexpr double H0_EMPTY = 1.0e-2;    // inverse Hessian scale with no history

/* ---------------------------------------------------------------------- */

MinLBFGS::MinLBFGS(LAMMPS *lmp) :
    MinLineSearch(lmp), mhist(20), nhist(0), head(0), svec(nullptr), yvec(nullptr), ys(nullptr),
    alph(nullptr), nresets(0)
{
}

/* ---------------------------------------------------------------------- */

MinLBFGS::~MinLBFGS()
{
  delete[] svec;
  delete[] yvec;
  delete[] ys;
  delete[] alph;
}

/* ---------------------------------------------------------------------- */

void MinLBFGS::init()
{
  MinLineSearch::init();
  if (nextra_global || nextra_atom)
    error->all(FLERR, "min_style lbfgs minimises atom coordinates only (no extra degrees of freedom)");
  delete[] svec;
  delete[] yvec;
  delete[] ys;
  delete[] alph;
  svec = new double *[mhist];
  yvec = new double *[mhist];
  ys = new double[mhist];
  alph = new double[mhist];
}

/* ---------------------------------------------------------------------- */

void MinLBFGS::setup_style()
{
  MinLineSearch::setup_style();    // x0, g, h: fix_minimize vectors 0, 1, 2
  for (int k = 0; k < 2 * mhist; k++) fix_minimize->add_vector(3);    // s_k = 3 + 2k, y_k = 4 + 2k
}

/* ---------------------------------------------------------------------- */

void MinLBFGS::reset_vectors()
{
  MinLineSearch::reset_vectors();
  for (int k = 0; k < mhist; k++) {
    svec[k] = fix_minimize->request_vector(3 + 2 * k);
    yvec[k] = fix_minimize->request_vector(4 + 2 * k);
  }
}

/* ---------------------------------------------------------------------- */

int MinLBFGS::modify_param(int narg, char **arg)
{
  if (strcmp(arg[0], "lbfgs/memory") == 0) {
    if (narg < 2) error->all(FLERR, "Illegal min_modify lbfgs/memory command");
    mhist = utils::inumeric(FLERR, arg[1], false, lmp);
    if (mhist < 1) error->all(FLERR, "min_modify lbfgs/memory must be >= 1");
    return 2;
  }
  return 0;
}

/* ---------------------------------------------------------------------- */

double MinLBFGS::dot(const double *a, const double *b)
{
  double me = 0.0, all;
  for (int i = 0; i < nvec; i++) me += a[i] * b[i];
  MPI_Allreduce(&me, &all, 1, MPI_DOUBLE, MPI_SUM, world);
  return all;
}

/* ----------------------------------------------------------------------
   line search along h from the current x (quench_lbfgs.py linemin_quadratic)
   etot: total energy at x on input, at the accepted point on output
   returns 0 on success (atom->x, atom->f, ecurrent at the accepted point), else the LAMMPS stop code
   with x, f, ecurrent back at the start
------------------------------------------------------------------------- */

int MinLBFGS::linemin_lbfgs(double &etot, double &alpha)
{
  const double enorm = output->thermo->normflag ? static_cast<double>(atom->natoms) : 1.0;
  const double eoriginal = etot;

  const double fh0 = dot(fvec, h);
  if (fh0 <= 0.0) return DOWNHILL;

  double hme = 0.0, hmaxall;
  for (int i = 0; i < nvec; i++) hme = MAX(hme, fabs(h[i]));
  MPI_Allreduce(&hme, &hmaxall, 1, MPI_DOUBLE, MPI_MAX, world);
  if (hmaxall == 0.0) return ZEROFORCE;
  const double alphamax = dmax / hmaxall;    // LAMMPS: also capped at 1 (see the header)

  fix_minimize->store_box();
  for (int i = 0; i < nvec; i++) x0[i] = xvec[i];

  alpha = MIN(1.0, alphamax);
  double alphaprev = 0.0, fhprev = fh0, engprev = eoriginal;

  while (true) {
    ecurrent = alpha_step(alpha, 1);
    const double ea = ecurrent * enorm;
    const double fh = dot(fvec, h);
    const double delfh = fh - fhprev;
    if (fabs(fh) < EPS_QUAD || fabs(delfh) < EPS_QUAD) {
      ecurrent = alpha_step(0.0, 0);
      return ZEROQUAD;
    }

    // secant (quadratic) step on f.h
    const double relerr = fabs(1.0 - (0.5 * (alpha - alphaprev) * (fh + fhprev) + ea) / engprev);
    const double alpha0 = alpha - (alpha - alphaprev) * fh / delfh;
    bool moved = false;
    if (relerr <= QUADRATIC_TOL && alpha0 > 0.0 && alpha0 < alphamax) {
      ecurrent = alpha_step(alpha0, 1);
      if (ecurrent * enorm - eoriginal < EMACH) {
        etot = ecurrent * enorm;
        alpha = alpha0;
        return 0;
      }
      moved = true;
    }

    // backtracking test on the trial step alpha
    const double de_ideal = -BACKTRACK_SLOPE * alpha * fh0;
    if (ea - eoriginal <= de_ideal) {
      if (moved) ecurrent = alpha_step(alpha, 1);    // back from alpha0 to the accepted trial step
      etot = ecurrent * enorm;
      return 0;
    }

    fhprev = fh;
    engprev = ea;
    alphaprev = alpha;
    alpha *= ALPHA_REDUCE;
    if (alpha <= 0.0 || de_ideal >= -EMACH) {
      ecurrent = alpha_step(0.0, 0);
      return ZEROALPHA;
    }
  }
}

/* ---------------------------------------------------------------------- */

int MinLBFGS::iterate(int maxiter)
{
  const double enorm = output->thermo->normflag ? static_cast<double>(atom->natoms) : 1.0;
  double etot = ecurrent * enorm;
  int failed = 0;
  nhist = head = 0;

  auto converged = [&]() {
    if (update->ftol <= 0.0) return false;
    double fdotf;
    if (normstyle == MAX) fdotf = fnorm_max();
    else if (normstyle == INF) fdotf = fnorm_inf();
    else fdotf = fnorm_sqr();
    return fdotf <= update->ftol * update->ftol;
  };

  for (int iter = 0; iter < maxiter; iter++) {
    if (converged()) return FTOL;
    if (timer->check_timeout(niter)) return TIMEOUT;

    const bigint ntimestep = ++update->ntimestep;
    niter++;

    // h = -H g with g = -f: two-loop recursion, newest pair first, then oldest first
    for (int i = 0; i < nvec; i++) h[i] = -fvec[i];
    for (int j = nhist - 1; j >= 0; j--) {
      const int k = (head + j) % mhist;
      alph[j] = dot(svec[k], h) / ys[k];
      for (int i = 0; i < nvec; i++) h[i] -= alph[j] * yvec[k][i];
    }
    double scale = H0_EMPTY;
    if (nhist) {
      const int k = (head + nhist - 1) % mhist;
      scale = ys[k] / dot(yvec[k], yvec[k]);
    }
    for (int i = 0; i < nvec; i++) h[i] *= scale;
    for (int j = 0; j < nhist; j++) {
      const int k = (head + j) % mhist;
      const double b = dot(yvec[k], h) / ys[k];
      for (int i = 0; i < nvec; i++) h[i] += svec[k][i] * (alph[j] - b);
    }
    for (int i = 0; i < nvec; i++) h[i] = -h[i];

    if (dot(h, fvec) <= 0.0) {    // not downhill: clear the history, follow the force
      nhist = head = 0;
      for (int i = 0; i < nvec; i++) h[i] = H0_EMPTY * fvec[i];
      nresets++;
    }

    for (int i = 0; i < nvec; i++) g[i] = fvec[i];    // force at the start of the step
    eprevious = ecurrent;
    const int fail = linemin_lbfgs(etot, alpha_final);
    if (fail) {
      if (failed || nhist == 0) return fail;
      nhist = head = 0;
      nresets++;
      failed = 1;
      continue;
    }
    failed = 0;

    if (neval >= update->max_eval) return MAXEVAL;
    if (fabs(ecurrent - eprevious) < update->etol * 0.5 * (fabs(ecurrent) + fabs(eprevious) + EPS_ENERGY))
      return ETOL;

    // new pair s = x - x0, y = g - f (x0 is kept consistent across PBC by fix_minimize), if s.y > 0
    double me = 0.0, sy;
    for (int i = 0; i < nvec; i++) me += (xvec[i] - x0[i]) * (g[i] - fvec[i]);
    MPI_Allreduce(&me, &sy, 1, MPI_DOUBLE, MPI_SUM, world);
    if (sy > 0.0) {
      int k;
      if (nhist < mhist) {
        k = (head + nhist) % mhist;
        nhist++;
      } else {
        k = head;
        head = (head + 1) % mhist;
      }
      for (int i = 0; i < nvec; i++) {
        svec[k][i] = xvec[i] - x0[i];
        yvec[k][i] = g[i] - fvec[i];
      }
      ys[k] = sy;
    }

    if (output->next == ntimestep) {
      timer->stamp();
      output->write(ntimestep);
      timer->stamp(Timer::OUTPUT);
    }
  }

  return converged() ? FTOL : MAXITER;
}
