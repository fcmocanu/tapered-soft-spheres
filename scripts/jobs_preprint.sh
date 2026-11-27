#!/bin/bash
# Write runs/jobs_preprint.txt: the preprint's convention, to retrace its modes. Diameters NOT rescaled
# (quantiles on [0.73, 1.62], <sigma> = 1.0066), number density 1, T_p = 0.1, 128 IS per model
# (4 trajectories x 32 snapshots, one quench each), same protocol as our rho = 1 set otherwise.
# Output runs/preprint/N1500/<model>/t*. Cost ~3-4 core-hours per model (m2), more for minf. Then:
#   python analysis/is_summary.py results/preprint_N1500 "m2:runs/preprint/N1500/m2/t*" "minf:runs/preprint/N1500/minf/t*" --modes dense --jobs 4
# MODELS="m2 minf poly" adds poly.
cd "$(dirname "$0")/.."
# MODELS other than the default get their own job file (a reused file would count its old jobs 1..n as done)
if [ -n "${MODELS:-}" ]; then J=runs/jobs_preprint_${MODELS// /_}.txt; else J=runs/jobs_preprint.txt; fi
mkdir -p runs; : > $J
for m in ${MODELS:-minf m2}; do for t in 1 2 3 4; do   # minf first: its parents also feed Fig. 8
  echo "NORESCALE=1 MAXITER=200000 scripts/make_is_ckpt.sh $m 1500 0.1 1 32 100 600 runs/preprint/N1500/$m/t$t $((81000 + 100 * t))" >> $J
done; done
echo "$(grep -c . $J) jobs in $J"
