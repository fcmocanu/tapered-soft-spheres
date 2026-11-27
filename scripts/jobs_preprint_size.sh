#!/bin/bash
# Write runs/jobs_preprint_size.txt: Fig. 9 (E_IS distributions vs N) in the preprint's convention (diameters NOT
# rescaled, number density 1, T_p = 0.1, the 1500 quantiles tiled N/1500 times). Energies only, so no Hessians are
# needed and N = 12000 is cheap to analyse. m = inf by default (the preprint's Fig. 9); MODELS="minf m2" adds m = 2.
# IS per size with n_IS * N ~ const (the spread of E_IS/N scales as 1/sqrt(N)); N = 1500 comes from jobs_preprint.sh.
#   N = 3000: 4 x 16 = 64   4500: 4 x 11 = 44   6000: 4 x 8 = 32   12000: 4 x 4 = 16
# Longest jobs first. Cost ~30-40 core-hours for m = inf (N = 12000 jobs ~3-4 h each). Then:
#   for N in 3000 4500 6000 12000; do python analysis/is_summary.py results/preprint_N$N "minf:runs/preprint/N$N/minf/t*" --modes none --jobs 4; done
#   python analysis/plot_eis.py figures/fig09_preprint.png "results/preprint_N1500_minf.npz|1500|N" \
#       "results/preprint_N3000_minf.npz|3000|N" "results/preprint_N4500_minf.npz|4500|N" \
#       "results/preprint_N6000_minf.npz|6000|N" "results/preprint_N12000_minf.npz|12000|N" --rho 1.0
cd "$(dirname "$0")/.."
# PARENTS=128 (10 Oct, the full size scan, redone on the cluster): 128 parents at every N, as NTRAJ trajectories x
#   128 / NTRAJ snapshots. Default NTRAJ = 16 (8 snapshots each) rather than N = 1500's 4 x 32: the snapshots are
#   independent either way (spacing 100 >> swap tau at T_p = 0.1), and 16 short trajectories fit the cluster's 12 h
#   limit (4 x 32 at N = 12000 is ~20 h per trajectory). Seeds 1000000 + 20 N + 1000 t (unique for t <= 16).
#   Then the successive quenches per N: ROOT=runs/preprint/N<N> MODELS=minf R=<64|48|32|16> CHAIN=1 scripts/jobs_requench.sh
# CHAIN=1 with PARENTS (m = 2 and poly for Fig. 9, Felix 13 Oct): each line also runs its trajectory's successive quenches
#   once the snapshots exist (R = 64 / 48 / 32 / 16 at N = 3000 / 4500 / 6000 / 12000 into runs/preprint/N<N>/<m>/qc, the
#   same lines and seeds as jobs_requench.sh CHAIN=1), so one submission covers parents and chains.
#   PARENTS=128 MODELS="m2 poly" CHAIN=1 MAXITER=2000000 scripts/jobs_preprint_size.sh  -> runs/jobs_preprint_size_128_m2poly.txt
# MAXITER (default 200000) is the FIRE cap of every quench; 2000000 for runs from 13 Oct, the cap the stalled quenches
#   of the other sets are continued to (scripts/jobs_continue.sh).
MAXITER=${MAXITER:-200000}; MS=${MODELS:-minf}
J=runs/jobs_preprint_size${PARENTS:+_$PARENTS}; [ "$MS" = minf ] || J=${J}_${MS// /}; J=$J.txt; mkdir -p runs; : > $J
for N in 12000 6000 4500 3000; do
  case $N in 3000) S=16 R=64;; 4500) S=11 R=48;; 6000) S=8 R=32;; 12000) S=4 R=16;; esac
  for m in $MS; do
    if [ -n "${PARENTS:-}" ]; then
      NT=${NTRAJ:-16}; S=$((PARENTS / NT))
      for t in $(seq 1 $NT); do
        d=runs/preprint/N$N/$m
        sb=$((2000000 + 200000 * t)); [ $t -le 4 ] && sb=$((50000 + 250 * t))   # jobs_requench.sh sbase
        c=""; [ -n "${CHAIN:-}" ] && c=" && SEED=$sb CHAIN=$R MAXITER=$MAXITER scripts/requench.sh $m 0.1 fire $d/qc $d/t$t/traj1_snap*.data"
        echo "NORESCALE=1 MAXITER=$MAXITER scripts/make_is_ckpt.sh $m $N 0.1 1 $S 100 600 $d/t$t $((1000000 + 20 * N + 1000 * t))$c" >> $J
      done
    else
      for t in 1 2 3 4; do
        echo "NORESCALE=1 MAXITER=$MAXITER scripts/make_is_ckpt.sh $m $N 0.1 1 $S 100 600 runs/preprint/N$N/$m/t$t $((80000 + N + 100 * t))" >> $J
      done
    fi
  done
done
echo "$(grep -c . $J) jobs in $J"
