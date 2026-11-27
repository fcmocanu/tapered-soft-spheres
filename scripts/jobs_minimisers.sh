#!/bin/bash
# Write runs/jobs_minimisers.txt: Fig. 8, the m = inf parents re-quenched with several minimisers, paired
# (every minimiser gets the same 100 MD steps from the same parent). One job per minimiser and trajectory.
#   CONV=standard (default): parents runs/rho1.0/N1500/minf/t*, adds HFTN to the existing FIRE/CG/SD/L-BFGS set
#   CONV=preprint:           parents runs/preprint/N1500/minf/t* (from jobs_preprint.sh): FIRE, CG, SD, L-BFGS
#                            (HFTN dropped for now, Felix 6 Oct; MINS=hftn adds it back)
# MINS overrides the list. Minimisers: fire, cg, sd, hftn (LAMMPS), lbfgs (scipy L-BFGS-B + Newton polish).
# Note: the preprint's "LBFGS" curve was LAMMPS's hftn (Hessian-free truncated Newton).
cd "$(dirname "$0")/.."
CONV=${CONV:-standard}
if [ "$CONV" = preprint ]; then R=runs/preprint/N1500; MINS=${MINS:-"fire cg sd lbfgs"}
else R=runs/rho1.0/N1500; MINS=${MINS:-"hftn"}; fi
J=runs/jobs_minimisers_$CONV.txt; mkdir -p runs; : > $J
for ms in $MINS; do for t in 1 2 3 4; do
  echo "MAXITER=200000 scripts/requench.sh minf 0.1 $ms $R/minimisers/$ms $R/minf/t$t/traj1_snap*.data" >> $J
done; done
echo "$(grep -c . $J) jobs in $J"
