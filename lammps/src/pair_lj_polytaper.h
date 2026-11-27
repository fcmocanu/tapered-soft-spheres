/* -*- c++ -*- ----------------------------------------------------------
   Polydisperse, non-additive inverse-power-law (n = 12) soft spheres with
   three ways of bringing the pair potential to zero at r_c = xcut*sigma_ij:

     lj/polysoft : polynomial (NBC) smoothing
                   V = (s/r)^12 + c0 + c2 (r/s)^2 + c4 (r/s)^4
     lj/msoft    : V = (s/rc)^12 [x^-12 - 1] tanh(kappa (1-x^2)^2)      (m = 2)
     lj/expsoft  : V = (s/rc)^12 [x^-12 - 1] tanh(kappa exp(x/(2(x-1)))) (m = inf)

   with x = r/rc, s = sigma_ij = (q_i+q_j)/2 * (1 - nonadd |q_i-q_j|)
   (per-atom diameters stored in atom->q, <sigma> = 1).

   Port to current LAMMPS of the pair styles of the original fork
   (same names and input syntax; formulas unchanged):
     pair_style  <style> cutoff [kappa value]
     pair_coeff  1 1 eps sigma rcut xcut nonadd      (eps, sigma, rcut unused)
   eps is ignored (energy unit), exactly as in the original code.
------------------------------------------------------------------------- */

#ifdef PAIR_CLASS
// clang-format off
PairStyle(lj/polysoft,PairLJPolySoft);
PairStyle(lj/msoft,PairLJMSoft);
PairStyle(lj/expsoft,PairLJExpSoft);
// clang-format on
#else

#ifndef LMP_PAIR_LJ_POLYTAPER_H
#define LMP_PAIR_LJ_POLYTAPER_H

#include "pair.h"

namespace LAMMPS_NS {

class PairLJPolyTaper : public Pair {
 public:
  PairLJPolyTaper(class LAMMPS *, int model);
  ~PairLJPolyTaper() override;
  void compute(int, int) override;
  void settings(int, char **) override;
  void coeff(int, char **) override;
  void init_style() override;
  void init_list(int, class NeighList *) override;
  double init_one(int, int) override;
  double single(int, int, int, int, double, double, double, double &) override;

  // energy and fpair (= -dV/dr / r) for one pair; returns 0 beyond rc
  int eval(double rsq, double qi, double qj, int itype, int jtype, double &e, double &fpair) const;

 protected:
  int model;    // 0 = poly, 1 = m=2, 2 = m=inf
  double cut_global, kappa;
  double c0, c2, c4;
  double **xcut, **nonadd;
  void allocate();
};

class PairLJPolySoft : public PairLJPolyTaper {
 public:
  PairLJPolySoft(class LAMMPS *lmp) : PairLJPolyTaper(lmp, 0) {}
};
class PairLJMSoft : public PairLJPolyTaper {
 public:
  PairLJMSoft(class LAMMPS *lmp) : PairLJPolyTaper(lmp, 1) {}
};
class PairLJExpSoft : public PairLJPolyTaper {
 public:
  PairLJExpSoft(class LAMMPS *lmp) : PairLJPolyTaper(lmp, 2) {}
};

}    // namespace LAMMPS_NS

#endif
#endif
