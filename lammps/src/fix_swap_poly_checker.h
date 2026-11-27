/* -*- c++ -*- ----------------------------------------------------------
   fix swap/poly/checker : parallel (checkerboard) diameter-swap Monte Carlo
   for continuously polydisperse systems (diameters in atom->q).

     fix ID group swap/poly/checker Nevery f seed T dq_max [keyword value ...]

     Nevery  : do one swap sweep every Nevery steps
     f       : attempts per participating atom per sweep (1.5 <-> 1.5N swaps)
     seed    : random seed
     T       : MC temperature
     dq_max  : reject swaps with |q_i - q_j| > dq_max without evaluating them
   keywords:
     cell  L         cell edge (default and minimum: pair cutoff)
     debug_subdomains px py pz   serial testing only: treat the box as if it
                     were split into px*py*pz subdomains (cell eligibility)

   Algorithm (one sweep, positions fixed):
     1. refresh pbc/exchange/borders/neighbor lists
     2. overlay a periodic grid of n_d cells per dimension (n_d even, or 1),
        cell edge l_d = L_d/n_d >= cutoff, shifted by a random offset drawn
        from a random stream shared by all procs
     3. colour cells with 2^D colours (parity of the cell index); cells of the
        same colour are separated by at least one cell >= cutoff, so swaps in
        different same-colour cells change disjoint sets of pair energies
     4. for each colour (random order): on every proc, in every cell of that
        colour lying entirely inside the proc's subdomain, attempt
        round(f * n_cell) swaps between two random atoms i != j of the cell,
        Metropolis on the change of the local energies of i and j;
        then forward-communicate q to ghosts
   Each cell update satisfies detailed balance at fixed positions; the set of
   cells, their colours and the number of attempts depend only on positions,
   the grid offset and the subdomain geometry, never on the diameters, so the
   composed sweep leaves the Boltzmann distribution invariant.  Cells that
   straddle a subdomain boundary are skipped for that sweep; the random offset
   makes every atom eligible in other sweeps.

   Requires atom_modify map array (ghost images of swapped atoms are updated
   immediately through atom->sametag).

   Output vector: [1] attempts, [2] accepted, [3] mean fraction of group atoms
   in eligible cells (per sweep, running average).
------------------------------------------------------------------------- */

#ifdef FIX_CLASS
// clang-format off
FixStyle(swap/poly/checker,FixSwapPolyChecker);
// clang-format on
#else

#ifndef LMP_FIX_SWAP_POLY_CHECKER_H
#define LMP_FIX_SWAP_POLY_CHECKER_H

#include "fix.h"
#include <vector>

namespace LAMMPS_NS {

class FixSwapPolyChecker : public Fix {
 public:
  FixSwapPolyChecker(class LAMMPS *, int, char **);
  ~FixSwapPolyChecker() override;
  int setmask() override;
  void init() override;
  void pre_exchange() override;
  int pack_forward_comm(int, int *, double *, int, int *) override;
  void unpack_forward_comm(int, int, double *) override;
  double compute_vector(int) override;

 private:
  int nevery, seed;
  double fattempt, beta, dq_max2, cell_user;
  int debug_sub[3];
  double nattempts, nsuccess, eligible_sum;
  long nsweeps;
  class RanPark *random_shared;
  class RanMars *random_local;

  double energy_nlist(int);
  void set_q(int, double);
  int swap_in_cell(const std::vector<int> &);
};

}    // namespace LAMMPS_NS

#endif
#endif
