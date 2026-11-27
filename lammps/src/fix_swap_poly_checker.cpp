/* ----------------------------------------------------------------------
   fix swap/poly/checker -- see fix_swap_poly_checker.h
------------------------------------------------------------------------- */

#include "fix_swap_poly_checker.h"

#include "atom.h"
#include "comm.h"
#include "domain.h"
#include "error.h"
#include "force.h"
#include "modify.h"
#include "neigh_list.h"
#include "neighbor.h"
#include "pair.h"
#include "random_mars.h"
#include "random_park.h"
#include "update.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>

using namespace LAMMPS_NS;
using namespace FixConst;

FixSwapPolyChecker::FixSwapPolyChecker(LAMMPS *lmp, int narg, char **arg) :
    Fix(lmp, narg, arg), random_shared(nullptr), random_local(nullptr)
{
  if (narg < 8) error->all(FLERR, "Illegal fix swap/poly/checker command");
  vector_flag = 1;
  size_vector = 3;
  global_freq = 1;
  extvector = 0;
  time_depend = 1;

  nevery = utils::inumeric(FLERR, arg[3], false, lmp);
  fattempt = utils::numeric(FLERR, arg[4], false, lmp);
  seed = utils::inumeric(FLERR, arg[5], false, lmp);
  double temperature = utils::numeric(FLERR, arg[6], false, lmp);
  double dq = utils::numeric(FLERR, arg[7], false, lmp);
  if (nevery <= 0 || fattempt < 0.0 || seed <= 0 || temperature <= 0.0)
    error->all(FLERR, "Illegal fix swap/poly/checker command");
  beta = 1.0 / (force->boltz * temperature);
  dq_max2 = dq * dq;
  cell_user = 0.0;
  debug_sub[0] = debug_sub[1] = debug_sub[2] = 0;

  int iarg = 8;
  while (iarg < narg) {
    if (strcmp(arg[iarg], "cell") == 0) {
      if (iarg + 2 > narg) error->all(FLERR, "Illegal fix swap/poly/checker command");
      cell_user = utils::numeric(FLERR, arg[iarg + 1], false, lmp);
      iarg += 2;
    } else if (strcmp(arg[iarg], "debug_subdomains") == 0) {
      if (iarg + 4 > narg) error->all(FLERR, "Illegal fix swap/poly/checker command");
      for (int d = 0; d < 3; d++) debug_sub[d] = utils::inumeric(FLERR, arg[iarg + 1 + d], false, lmp);
      if (comm->nprocs > 1) error->all(FLERR, "debug_subdomains is for serial runs only");
      iarg += 4;
    } else
      error->all(FLERR, "Unknown fix swap/poly/checker keyword {}", arg[iarg]);
  }

  random_shared = new RanPark(lmp, seed);
  random_local = new RanMars(lmp, seed + 7919 * (comm->me + 1));
  force_reneighbor = 1;
  next_reneighbor = update->ntimestep + 1;
  nattempts = nsuccess = eligible_sum = 0.0;
  nsweeps = 0;
  comm_forward = 1;
}

FixSwapPolyChecker::~FixSwapPolyChecker()
{
  delete random_shared;
  delete random_local;
}

int FixSwapPolyChecker::setmask()
{
  return PRE_EXCHANGE;
}

void FixSwapPolyChecker::init()
{
  if (!atom->q_flag) error->all(FLERR, "fix swap/poly/checker requires atom attribute q");
  if (!force->pair) error->all(FLERR, "fix swap/poly/checker requires a pair style");
  if (domain->triclinic) error->all(FLERR, "fix swap/poly/checker does not support triclinic boxes");
  if (!domain->xperiodic || !domain->yperiodic || !domain->zperiodic)
    error->all(FLERR, "fix swap/poly/checker requires a fully periodic box");
  if (atom->map_style == Atom::MAP_NONE)
    error->all(FLERR, "fix swap/poly/checker requires an atom map (atom_modify map array)");
}

/* set q of local atom i and of all its ghost images on this proc: a cell can
   interact with itself through the periodic boundary on this proc (wrapped
   cells, or n_d = 1), so ghost copies must follow each trial swap */
void FixSwapPolyChecker::set_q(int i, double v)
{
  double *q = atom->q;
  for (int k = i; k >= 0; k = atom->sametag[k]) q[k] = v;
}

/* ---------------------------------------------------------------------- */

void FixSwapPolyChecker::pre_exchange()
{
  if (next_reneighbor != update->ntimestep) return;
  if (!force->pair->listfull)
    error->all(FLERR, "fix swap/poly/checker requires a pair style providing a full neighbor list");

  domain->pbc();
  comm->exchange();
  comm->borders();
  if (modify->n_pre_neighbor) modify->pre_neighbor();
  neighbor->build(1);

  const double cutoff = force->pair->cutforce;
  const double cell = (cell_user > 0.0) ? cell_user : cutoff;
  if (cell < cutoff) error->all(FLERR, "fix swap/poly/checker: cell {} < pair cutoff {}", cell, cutoff);

  // grid: n_d even (so the colouring is consistent across the periodic
  // boundary) with edge >= cell, or a single cell if the box is too small
  int n[3], ncol[3];
  double len[3], off[3];
  for (int d = 0; d < 3; d++) {
    int nd = static_cast<int>(floor(domain->prd[d] / cell));
    nd -= nd % 2;
    if (nd < 2) nd = 1;
    n[d] = nd;
    ncol[d] = (nd == 1) ? 1 : 2;
    len[d] = domain->prd[d] / nd;
    off[d] = random_shared->uniform() * len[d];    // shared stream: same on all procs
  }
  const int ncolours = ncol[0] * ncol[1] * ncol[2];
  std::vector<int> order(ncolours);
  for (int c = 0; c < ncolours; c++) order[c] = c;
  for (int c = ncolours - 1; c > 0; c--) {
    int k = static_cast<int>((c + 1) * random_shared->uniform());
    if (k > c) k = c;
    std::swap(order[c], order[k]);
  }

  // subdomain bounds used for eligibility (real ones, or the debug split)
  double slo[3], shi[3];
  int single[3];
  for (int d = 0; d < 3; d++) {
    slo[d] = domain->sublo[d];
    shi[d] = domain->subhi[d];
    single[d] = (comm->procgrid[d] == 1);
  }

  // assign local group atoms to eligible cells
  double **x = atom->x;
  int *mask = atom->mask;
  int nlocal = atom->nlocal;
  std::map<long, std::vector<int>> cells;
  long ngroup_local = 0, neligible_local = 0;

  for (int i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit)) continue;
    ngroup_local++;
    long key = 0;
    bool ok = true;
    for (int d = 0; d < 3 && ok; d++) {
      double u = x[i][d] - domain->boxlo[d] - off[d];
      int c = static_cast<int>(floor(u / len[d]));
      c = ((c % n[d]) + n[d]) % n[d];
      if (debug_sub[d] > 1) {
        // cell c covers [boxlo+off+c*len, +len); pieces beyond boxhi wrap
        double lo = domain->boxlo[d] + off[d] + c * len[d];
        double hi = lo + len[d];
        double w = domain->prd[d] / debug_sub[d];
        if (hi > domain->boxhi[d]) ok = false;    // wraps around: spans first and last piece
        else {
          int plo = static_cast<int>(floor((lo - domain->boxlo[d]) / w));
          int phi = static_cast<int>(floor((hi - domain->boxlo[d]) / w - 1e-12));
          if (plo != phi) ok = false;
        }
      } else if (!single[d]) {
        double lo = domain->boxlo[d] + off[d] + c * len[d];
        double hi = lo + len[d];
        if (hi > domain->boxhi[d]) ok = false;
        else if (lo < slo[d] || hi > shi[d]) ok = false;
      }
      key = key * n[d] + c;
    }
    if (!ok) continue;
    neligible_local++;
    cells[key].push_back(i);
  }

  // colour of each cell = parity pattern of its indices
  std::vector<std::vector<const std::vector<int> *>> bycolour(ncolours);
  for (auto &kv : cells) {
    long key = kv.first;
    int cz = key % n[2];
    long r = key / n[2];
    int cy = r % n[1];
    int cx = r / n[1];
    int col = (ncol[0] > 1 ? cx % 2 : 0) + 2 * (ncol[1] > 1 ? cy % 2 : 0) + 4 * (ncol[2] > 1 ? cz % 2 : 0);
    // compact colour index
    int ci = 0, mult = 1;
    int bits[3] = {col & 1, (col >> 1) & 1, (col >> 2) & 1};
    for (int d = 0; d < 3; d++) {
      if (ncol[d] > 1) {
        ci += bits[d] * mult;
        mult *= 2;
      }
    }
    bycolour[ci].push_back(&kv.second);
  }

  long att_local = 0, acc_local = 0;
  for (int s = 0; s < ncolours; s++) {
    for (auto *cl : bycolour[order[s]]) {
      int nc = static_cast<int>(cl->size());
      if (nc < 2) continue;
      double want = fattempt * nc;
      long na = static_cast<long>(floor(want));
      if (random_local->uniform() < want - na) na++;
      for (long a = 0; a < na; a++) acc_local += swap_in_cell(*cl);
      att_local += na;
    }
    comm->forward_comm(this);    // ghosts see this colour's accepted swaps
  }

  double loc[4] = {(double) att_local, (double) acc_local, (double) neligible_local, (double) ngroup_local};
  double all[4];
  MPI_Allreduce(loc, all, 4, MPI_DOUBLE, MPI_SUM, world);
  nattempts += all[0];
  nsuccess += all[1];
  nsweeps++;
  eligible_sum += (all[3] > 0) ? all[2] / all[3] : 0.0;

  next_reneighbor = update->ntimestep + nevery;
}

int FixSwapPolyChecker::swap_in_cell(const std::vector<int> &cl)
{
  const int nc = static_cast<int>(cl.size());
  int a = static_cast<int>(nc * random_local->uniform());
  int b = static_cast<int>((nc - 1) * random_local->uniform());
  if (a >= nc) a = nc - 1;
  if (b >= nc - 1) b = nc - 2;
  if (b >= a) b++;    // uniform over ordered pairs with a != b
  int i = cl[a], j = cl[b];
  double *q = atom->q;
  double qi = q[i], qj = q[j];
  if ((qi - qj) * (qi - qj) > dq_max2) return 0;
  double e_pre = energy_nlist(i) + energy_nlist(j);
  set_q(i, qj);
  set_q(j, qi);
  double e_post = energy_nlist(i) + energy_nlist(j);
  double dE = e_post - e_pre;
  if (dE <= 0.0 || random_local->uniform() < exp(-beta * dE)) return 1;
  set_q(i, qi);
  set_q(j, qj);
  return 0;
}

double FixSwapPolyChecker::energy_nlist(int i)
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

int FixSwapPolyChecker::pack_forward_comm(int nsend, int *list, double *buf, int, int *)
{
  for (int k = 0; k < nsend; k++) buf[k] = atom->q[list[k]];
  return nsend;
}

void FixSwapPolyChecker::unpack_forward_comm(int nrecv, int first, double *buf)
{
  for (int k = 0; k < nrecv; k++) atom->q[first + k] = buf[k];
}

double FixSwapPolyChecker::compute_vector(int n)
{
  if (n == 0) return nattempts;
  if (n == 1) return nsuccess;
  return nsweeps ? eligible_sum / nsweeps : 0.0;
}
