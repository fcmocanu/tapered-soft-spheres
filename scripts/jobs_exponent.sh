#!/bin/bash
# Write runs/jobs_exponent.txt: the exponent ensemble at rho = 1, N = 1500, T_p = 0.1.
# Trajectories 5..NT (default 32) for m2 and minf, 32 independent parents each, same protocol as
# trajectories 1-4, so together 32 * NT parents per model (1024 by default), one quench each.
# Analysis: scripts/paper_figures.sh summaries (lowest 120 modes by ARPACK, ~2 s per minimum),
# then analysis/exponent_draft.py results/rho1_N1500low_m2.npz results/rho1_N1500low_minf.npz
# Run with: scripts/run_jobs.sh runs/jobs_exponent.txt 6      (about 7-8 h on 6 cores)
cd "$(dirname "$0")/.."
NT=${NT:-32}; MODELS=${MODELS:-"minf m2"}
J=runs/jobs_exponent.txt; mkdir -p runs; : > $J
for t in $(seq 5 $NT); do for m in $MODELS; do
  echo "MAXITER=200000 scripts/make_is_ckpt.sh $m 1500 0.1 1 32 100 600 runs/rho1.0/N1500/$m/t$t $((10000 + 100 * t))" >> $J
done; done
echo "$(grep -c . $J) jobs in $J"
