#!/bin/bash
# NOTE: in.quench draws fresh velocities since 6 Oct (a7d9860; the 29 Sep fix never reached the file). Before
# that the replicas of a snapshot differed only by the CSVR seed and mostly reached the same minimum at
# T_p <= 0.1 (T_p 0.2 / 1.0 decorrelate anyway). Re-quench data at T_p <= 0.1 from before 6 Oct are void.
# Write runs/jobs_requench.txt: extra quenches of the existing rho = 1, N = 1500 parents (the
# paper's 128 x 128 protocol, with R replicas instead of 128). Replica r re-quenches every parent
# of trajectories 1-4 after 100 MD steps with seed SEED = 50000 + 1000 r + 250 t (t = trajectory; requench.sh
# adds 7 k for snapshot k, so no two parents or replicas share velocities), into
# runs/rho1.0/N1500/<model>/q/r<r>/. File names repeat across replicas, so the analysis groups the
# replicas by parent and the bootstrap resamples parents.
# Default: the draft's 128 x 128 (R = 128 replicas per parent), models in order m2, minf, poly
# (one model's replicas complete before the next starts). ~9 h per model for m2 and poly,
# ~28 h for minf (slow FIRE) on 6 cores; quench logs are deleted (ISRESULT kept).
# Usage: [R=128] [MODELS="m2 minf poly"] [MS=cg] [ROOT=runs/rho1.0/N1500] scripts/jobs_requench.sh; then
#        scripts/run_jobs.sh runs/jobs_requench[_<tag>].txt 6
#   ROOT=runs/preprint/N1500 re-quenches the preprint-convention parents (the paper's convention).
#   MS defaults to cg since 9 Nov 2026 (fire before: pass MS=fire to regenerate the older FIRE lists).
#   Output ROOT/<model>/q/r<r> for FIRE, ROOT/<model>/q_<MS>/r<r> for other minimisers. The replica seeds depend only
#   on r, so replica r of every minimiser starts from the same configuration (paired minimiser comparison).
#   A non-default ROOT or MS writes its own job file (runs/jobs_requench_<conv>_<MS>.txt), so running one set never
#   marks another as done. TAG=<name> appends _<name> to the file name: use it to queue further models while another
#   list of the same ROOT/MS is running, e.g. ROOT=runs/preprint/N1500 MODELS="m2 poly" TAG=m2poly (a regenerated file
#   with the same name would be re-indexed under the running runner).
#   TP=<T> sets the temperature of the 100-step MD segment before each quench (default 0.1 = T_p of the N1500 sets); use
#   it with the T_p-scan parents (Fig. 11), e.g. ROOT=runs/preprint/Tp0.06 TP=0.06 MODELS=minf. A ROOT other than
#   .../N1500 adds its own name to the job file (runs/jobs_requench_preprint_Tp0.06_fire.txt).
#   Jobs are ordered replica by replica (r = 1 for all 128 parents, then r = 2, ...), so a partly finished list is
#   already a usable 128 x r ensemble (summarise it with QN = 128 r).
# 128 x 128 is the maximum ensemble for this project (Felix, 30 Sep).
# CHAIN=1: successive quenches instead of replicas (requench.sh CHAIN mode, the preprint's protocol as Felix recalls
#   it, 10 Oct): one job per parent, R quenches in a row, each from the end of the previous MD segment, into
#   ROOT/<model>/qc/r<r> (qc_<MS> for other minimisers); quench 1 equals replica r1. NSNAP=<n> takes only the first n
#   snapshots of each trajectory (a pilot: NSNAP=4 R=32 gives 16 parents x 32). Job file name ends in _chain.
cd "$(dirname "$0")/.."
R=${R:-128}; MODELS=${MODELS:-"m2 minf poly"}; MS=${MS:-cg}; ROOT=${ROOT:-runs/rho1.0/N1500}; TP=${TP:-0.1}; MAXITER=${MAXITER:-200000}
Q=q; [ "$MS" = fire ] || Q=q_$MS
[ -n "${CHAIN:-}" ] && Q=qc${Q#q}
if [ "$ROOT" = runs/rho1.0/N1500 ] && [ "$MS" = fire ]; then J=runs/jobs_requench.txt
elif [ "$(basename "$ROOT")" = N1500 ]; then J=runs/jobs_requench_$(basename "$(dirname "$ROOT")")_$MS.txt
else J=runs/jobs_requench_$(basename "$(dirname "$ROOT")")_$(basename "$ROOT")_$MS.txt; fi
[ -n "${CHAIN:-}" ] && J=${J%.txt}_chain.txt
[ -n "${TAG:-}" ] && J=${J%.txt}_$TAG.txt
mkdir -p runs; : > $J
trajs() { ls -d $ROOT/$1/t[0-9]* 2>/dev/null | sed 's#.*/t##' | sort -n; }   # trajectory numbers of model $1
sbase() { [ $1 -le 4 ] && echo $((50000 + 250 * $1)) || echo $((2000000 + 200000 * $1)); }   # t <= 4: as before;
# more trajectories (size scan) get their own range, so seed + 1000 r + 7 k never repeats across parents and replicas
if [ -n "${CHAIN:-}" ]; then
  for m in $MODELS; do for t in $(trajs $m); do
    i=0; for s in $ROOT/$m/t$t/traj1_snap*.data; do
      i=$((i + 1)); [ -n "${NSNAP:-}" ] && [ $i -gt $NSNAP ] && break
      echo "SEED=$(sbase $t) K0=$((i - 1)) CHAIN=$R MAXITER=$MAXITER scripts/requench.sh $m $TP $MS $ROOT/$m/$Q $s" >> $J
    done
  done; done
  echo "$(grep -c . $J) jobs in $J (successive quenches: $R per parent, minimiser $MS, MD at T = $TP, parents in $ROOT)"
  exit 0
fi
for m in $MODELS; do for r in $(seq 1 $R); do for t in $(trajs $m); do
  echo "SEED=$(( $(sbase $t) + 1000 * r)) MAXITER=$MAXITER scripts/requench.sh $m $TP $MS $ROOT/$m/$Q/r$r $ROOT/$m/t$t/traj1_snap*.data" >> $J
done; done; done
echo "$(grep -c . $J) jobs in $J ($R replicas per parent, minimiser $MS, MD at T = $TP, parents in $ROOT)"
