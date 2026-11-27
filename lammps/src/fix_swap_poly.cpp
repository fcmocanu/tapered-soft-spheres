/* ----------------------------------------------------------------------
   fix swap/poly -- see fix_swap_poly.h

   Changes with respect to the original fork (fix_atom_poly_swap.cpp):
   1. force_reneighbor = 1, so LAMMPS reneighbors on every swap step and
      pre_exchange() is actually executed every Nevery steps (with 0 the swap
      block only ran if a reneighboring happened to fall on that exact step,
      and then never again).
   2. positions/ghosts/neighbor lists are refreshed (pbc, exchange, borders,
      neighbor build) before the swap block, as in the stock fix atom/swap,
      so local energies use current ghost positions.
   3. i == j picks are rejected (they used to count as accepted swaps).
   4. unused semi-grand / region / mass-ratio code removed.
   The Metropolis rule, the local-energy evaluation and the ghost
   communication logic are unchanged.
------------------------------------------------------------------------- */

#include "fix_swap_poly.h"

#include "atom.h"
#include "comm.h"
#include "domain.h"
#include "error.h"
#include "force.h"
#include "modify.h"
#include "neigh_list.h"
#include "neighbor.h"
#include "pair.h"
#include "random_park.h"
#include "update.h"

#include <cmath>
#include <cstring>

using namespace LAMMPS_NS;
using namespace FixConst;

FixSwapPoly::FixSwapPoly(LAMMPS *lmp, int narg, char **arg) :
    Fix(lmp, narg, arg), random_equal(nullptr)
{
  if (narg < 8) error->all(FLERR, "Illegal fix swap/poly command");
  vector_flag = 1;
  size_vector = 3;
  global_freq = 1;
  extvector = 0;
  restart_global = 1;
  time_depend = 1;

  nevery = utils::inumeric(FLERR, arg[3], false, lmp);
  ncycles = utils::inumeric(FLERR, arg[4], false, lmp);
  seed = utils::inumeric(FLERR, arg[5], false, lmp);
  double temperature = utils::numeric(FLERR, arg[6], false, lmp);
  double dq = utils::numeric(FLERR, arg[7], false, lmp);
  if (nevery <= 0 || ncycles < 0 || seed <= 0 || temperature <= 0.0)
    error->all(FLERR, "Illegal fix swap/poly command");
  beta = 1.0 / (force->boltz * temperature);
  dq_max2 = dq * dq;

  int iarg = 8;
  while (iarg < narg) {
    if (strcmp(arg[iarg], "types") == 0) {
      iarg++;
      while (iarg < narg && !isalpha(arg[iarg][0])) iarg++;
    } else if (strcmp(arg[iarg], "ke") == 0) {
      iarg += 2;
    } else
      error->all(FLERR, "Unknown fix swap/poly keyword {}", arg[iarg]);
  }

  random_equal = new RanPark(lmp, seed);
  force_reneighbor = 1;
  next_reneighbor = update->ntimestep + 1;
  nattempts = nsuccess = nevaluated = 0.0;
  comm_forward = 2;
}

FixSwapPoly::~FixSwapPoly()
{
  delete random_equal;
}

int FixSwapPoly::setmask()
{
  return PRE_EXCHANGE;
}

void FixSwapPoly::init()
{
  if (!atom->q_flag) error->all(FLERR, "fix swap/poly requires atom attribute q");
  // the pair style's full list only exists after neighbor->init(), which runs
  // after fix init(); it is checked in pre_exchange() instead
  if (!force->pair) error->all(FLERR, "fix swap/poly requires a pair style");
}

void FixSwapPoly::pre_exchange()
{
  if (next_reneighbor != update->ntimestep) return;
  if (!force->pair->listfull)
    error->all(FLERR, "fix swap/poly requires a pair style providing a full neighbor list");

  if (domain->triclinic) domain->x2lamda(atom->nlocal);
  domain->pbc();
  comm->exchange();
  comm->borders();
  if (domain->triclinic) domain->lamda2x(atom->nlocal + atom->nghost);
  if (modify->n_pre_neighbor) modify->pre_neighbor();
  neighbor->build(1);

  int nlocal = atom->nlocal;
  MPI_Allreduce(&nlocal, &nlocal_all, 1, MPI_INT, MPI_SUM, world);
  MPI_Scan(&nlocal, &nlocal_before, 1, MPI_INT, MPI_SUM, world);
  nlocal_before -= nlocal;

  int acc = 0;
  for (int n = 0; n < ncycles; n++) acc += attempt_swap();
  nattempts += ncycles;
  nsuccess += acc;

  next_reneighbor = update->ntimestep + nevery;
}

int FixSwapPoly::near_boundary(int i)
{
  double **x = atom->x;
  for (int k = 0; k < 3; k++)
    if (x[i][k] <= domain->sublo[k] + comm->cutghost[k] ||
        x[i][k] >= domain->subhi[k] - comm->cutghost[k])
      return 1;
  return 0;
}

int FixSwapPoly::attempt_swap()
{
  // same random stream on all procs: i is chosen globally, j among the
  // atoms owned by the same proc as i
  int i = -1, j = -1;
  int iglobal = static_cast<int>(nlocal_all * random_equal->uniform());
  double rj = random_equal->uniform();
  if (iglobal >= nlocal_before && iglobal < nlocal_before + atom->nlocal) {
    i = iglobal - nlocal_before;
    j = static_cast<int>(atom->nlocal * rj);
  }

  int flag_local = 0, flag = 0;
  double qi = 0.0, qj = 0.0;
  if (i >= 0 && i != j) {
    qi = atom->q[i];
    qj = atom->q[j];
    if ((qj - qi) * (qj - qi) <= dq_max2) flag_local = 1 + near_boundary(i) + near_boundary(j);
  }
  MPI_Allreduce(&flag_local, &flag, 1, MPI_INT, MPI_SUM, world);
  if (flag == 0) return 0;

  nevaluated += 1.0;
  double rmetro = random_equal->uniform();
  double e_pre = 0.0;
  if (flag_local) {
    e_pre = energy_nlist(i) + energy_nlist(j);
    atom->q[i] = qj;
    atom->q[j] = qi;
  }
  if (flag == 3) comm->forward_comm(this);

  int acc_local = 0, acc = 0;
  if (flag_local) {
    double e_post = energy_nlist(i) + energy_nlist(j);
    if (rmetro < exp(beta * (e_pre - e_post))) acc_local = 1;
    else {
      atom->q[i] = qi;
      atom->q[j] = qj;
    }
  }
  MPI_Allreduce(&acc_local, &acc, 1, MPI_INT, MPI_SUM, world);

  if (acc) {
    if (flag == 2) comm->forward_comm(this);
    return 1;
  }
  if (flag == 3) comm->forward_comm(this);
  return 0;
}

double FixSwapPoly::energy_nlist(int i)
{
  double **x = atom->x;
  int *type = atom->type;
  double **cutsq = force->pair->cutsq;
  NeighList *list = force->pair->listfull;
  int *jlist = list->firstneigh[i];
  int jnum = list->numneigh[i];
  int itype = type[i];
  double fdummy, e = 0.0;
  for (int jj = 0; jj < jnum; jj++) {
    int j = jlist[jj] & NEIGHMASK;
    double dx = x[i][0] - x[j][0];
    double dy = x[i][1] - x[j][1];
    double dz = x[i][2] - x[j][2];
    double rsq = dx * dx + dy * dy + dz * dz;
    if (rsq < cutsq[itype][type[j]])
      e += force->pair->single(i, j, itype, type[j], rsq, 1.0, 1.0, fdummy);
  }
  return e;
}

int FixSwapPoly::pack_forward_comm(int n, int *list, double *buf, int, int *)
{
  int m = 0;
  for (int k = 0; k < n; k++) {
    buf[m++] = atom->type[list[k]];
    buf[m++] = atom->q[list[k]];
  }
  return m;
}

void FixSwapPoly::unpack_forward_comm(int n, int first, double *buf)
{
  int m = 0;
  for (int k = first; k < first + n; k++) {
    atom->type[k] = static_cast<int>(buf[m++]);
    atom->q[k] = buf[m++];
  }
}

double FixSwapPoly::compute_vector(int n)
{
  if (n == 0) return nattempts;
  if (n == 1) return nsuccess;
  return nevaluated;
}

void FixSwapPoly::write_restart(FILE *fp)
{
  double list[2];
  list[0] = random_equal->state();
  list[1] = next_reneighbor;
  if (comm->me == 0) {
    int size = 2 * sizeof(double);
    fwrite(&size, sizeof(int), 1, fp);
    fwrite(list, sizeof(double), 2, fp);
  }
}

void FixSwapPoly::restart(char *buf)
{
  double *list = (double *) buf;
  random_equal->reset(static_cast<int>(list[0]));
  next_reneighbor = static_cast<bigint>(list[1]);
}
