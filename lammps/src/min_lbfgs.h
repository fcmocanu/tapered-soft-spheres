/* -*- c++ -*- ----------------------------------------------------------
   min_style lbfgs: limited-memory BFGS with the quadratic line search of LAMMPS (min_linesearch.cpp),
   a port of tools/quench_lbfgs.py (pss). See min_lbfgs.cpp.
------------------------------------------------------------------------- */

#ifdef MINIMIZE_CLASS
// clang-format off
MinimizeStyle(lbfgs,MinLBFGS);
// clang-format on
#else

#ifndef LMP_MIN_LBFGS_H
#define LMP_MIN_LBFGS_H

#include "min_linesearch.h"

namespace LAMMPS_NS {

class MinLBFGS : public MinLineSearch {
 public:
  MinLBFGS(class LAMMPS *);
  ~MinLBFGS() override;
  void init() override;
  void setup_style() override;
  void reset_vectors() override;
  int modify_param(int, char **) override;
  int iterate(int) override;

 protected:
  int mhist;          // history length m (min_modify lbfgs/memory, default 20)
  int nhist, head;    // pairs stored, slot of the oldest
  double **svec;      // steps s = x_new - x_old, stored by fix_minimize
  double **yvec;      // force changes y = f_old - f_new, stored by fix_minimize
  double *ys;         // y.s of each stored pair
  double *alph;       // two-loop coefficients
  int nresets;        // history cleared (direction not downhill or line search failed)

  double dot(const double *, const double *);
  int linemin_lbfgs(double &, double &);
};

}    // namespace LAMMPS_NS

#endif
#endif
