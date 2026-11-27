/* -*- c++ -*- ----------------------------------------------------------
   fix swap/poly : Monte Carlo exchange of per-atom diameters (atom->q)
   between random pairs of atoms (hybrid swap MC for continuously
   polydisperse systems).  Port of the original fork's fix to current
   LAMMPS, same syntax:

     fix ID group swap/poly Nevery Ncycles seed T dq_max types 1 1 [ke yes|no]

   Every Nevery steps Ncycles swap attempts are made; each exchanges q_i and
   q_j and is accepted with Metropolis probability using the change of the
   local energies of i and j.  Pairs with |q_i - q_j| > dq_max are rejected
   without evaluating the energy (symmetric, so detailed balance holds).
   "types" and "ke" are accepted for backwards compatibility and ignored.

   Output vector: [1] attempts, [2] accepted, [3] attempts with i != j and
   |dq| <= dq_max (i.e. with an energy evaluation).
------------------------------------------------------------------------- */

#ifdef FIX_CLASS
// clang-format off
FixStyle(swap/poly,FixSwapPoly);
// clang-format on
#else

#ifndef LMP_FIX_SWAP_POLY_H
#define LMP_FIX_SWAP_POLY_H

#include "fix.h"

namespace LAMMPS_NS {

class FixSwapPoly : public Fix {
 public:
  FixSwapPoly(class LAMMPS *, int, char **);
  ~FixSwapPoly() override;
  int setmask() override;
  void init() override;
  void pre_exchange() override;
  int pack_forward_comm(int, int *, double *, int, int *) override;
  void unpack_forward_comm(int, int, double *) override;
  double compute_vector(int) override;
  void write_restart(FILE *) override;
  void restart(char *) override;

 private:
  int nevery, ncycles, seed;
  double beta, dq_max2;
  int nlocal_all, nlocal_before;
  double nattempts, nsuccess, nevaluated;
  class RanPark *random_equal;

  int attempt_swap();
  double energy_nlist(int);
  int near_boundary(int);
};

}    // namespace LAMMPS_NS

#endif
#endif
