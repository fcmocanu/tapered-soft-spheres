#!/bin/bash
# For the cluster (11 Oct): the summaries (scripts/preprint_figures.sh names) of the cluster sets as job lists, cut
# into parts of about an hour so they fit the 12 h limit and fill every core of a node.
#   runs/jobs_summ.txt        one line per part: is_summary.py --part I/N --cache (one process each); a stopped part
#                             resumes from the cache
#   runs/jobs_summ_final.txt  one line per set, after all its parts: reads the cache, writes results/preprint_<set>_<m>.npz
# Only sets whose minima are all there get lines, and sets that already have an npz are skipped, so run it again
# as more sets finish (a new run rewrites both lists).
#   scripts/jobs_summaries.sh
#   awk '{print > sprintf("runs/jobs_summ_c%02d.txt", (NR - 1) % 5 + 1)}' runs/jobs_summ.txt     # round robin: mixes sizes
#   for f in runs/jobs_summ_c0*.txt; do NPROC=60 sbatch --export=ALL scripts/run_chunk.sbatch $f; done
#   (60 processes: an N = 12000 part peaks at ~3 GB, and the largest parts come first on every node, 256 GB)
#   then, once those are done: NPROC=16 sbatch --export=ALL scripts/run_chunk.sbatch runs/jobs_summ_final.txt
# Sets (128 parents each; chains in <QD>/ and <QD>_<minimiser>/, QD = qc):
#   N1500_<m>, Tp<T>_N1500_minf   t*, 128 x 1        dense             Figs. 5, 11 (128 x 1)
#   N<N>_minf (N >= 3000)         t*, 128 x 1        none (energies)   Fig. 9
#   N1500q_<m>                    128 x 128          sparse k = 120    Figs. 6, 7 (minf FIRE is also Fig. 8's FIRE)
#   min_<ms>_minf                 cg sd lbfgs        sparse k = 120    Fig. 8
#   Tp<T>q_N1500_minf             T_p 0.06 ... 1.0   sparse k = 120    Fig. 11
#   N<N>scan_<m2|poly>            N = 3000 ... 12000, 128 x 64 / 48 / 32 / 16, energy only   Fig. 9
#   N<N>scan_minf                 N = 1500 ... 12000, 128 x 128 / 64 / 48 / 32 / 16          Figs. 9, 10
#                                 SCAN=sparse (default): k = N/10, the originals' number of modes (N/10 - 2 non-zero);
#                                 ~21 min and ~3 GB per minimum at N = 12000.  SCAN=partial: lowest 10 % of 3N (dsyevr),
#                                 ~2 h and ~12 GB per minimum at N = 12000 (timed 11 Oct: 13 s / 116 s at N = 1500 / 3000,
#                                 ~N^3), so run those parts on icelake-himem with NPROC=36.
set -eu
cd "$(dirname "$0")/.."
RUNS=${RUNS:-runs/preprint}; P=${P:-results/preprint}; QD=${QD:-qc}; PY=${PY:-python3}; SCAN=${SCAN:-sparse}
J=runs/jobs_summ.txt; F=runs/jobs_summ_final.txt; : > $J; : > $F

add() {        # add OUT MODEL DIRGLOB WANT PER "is_summary options": parts of PER minima, then the final line
  local out=$1 m=$2 g=$3 want=$4 per=$5 opt=$6 n np i c
  [ -f "${out}_$m.npz" ] && return 0
  n=$(find $g -maxdepth 1 -name 'IS_*.dump' 2>/dev/null | wc -l)
  if [ "$n" -lt "$want" ]; then echo "  not yet ${out}_$m: $n of $want minima"; return 0; fi
  np=$(( (n + per - 1) / per )); c=results/cache/$(basename "$out")_$m
  for i in $(seq 1 $np); do echo "$PY analysis/is_summary.py $out $m:'$g' $opt --jobs 1 --cache $c --part $i/$np" >> $J; done
  echo "$PY analysis/is_summary.py $out $m:'$g' $opt --jobs 1 --cache $c > ${out}_$m.log" >> $F
  echo "  ${out}_$m: $n minima, $np part(s)"
}

# largest N first, so the longest parts start first
for N in 12000 6000 4500 3000 1500; do
  case $N in 1500) R=128 PER=512;; 3000) R=64 PER=128;; 4500) R=48 PER=48;; 6000) R=32 PER=16;; 12000) R=16 PER=4;; esac
  opt="--modes sparse --k $((N / 10))"
  if [ "$SCAN" = partial ]; then opt="--modes partial --frac 0.1"; PER=$(( PER > 4 ? PER / 4 : 1 )); fi
  add ${P}_N${N}scan minf "$RUNS/N$N/minf/$QD/r*" $((128 * R)) $PER "$opt"
  [ $N = 1500 ] || add ${P}_N$N minf "$RUNS/N$N/minf/t*" 128 128 "--modes none"
  # m = 2 and poly (Fig. 9, 13 Oct): energies only, no Hessian, seconds per minimum
  [ $N = 1500 ] || for m in m2 poly; do add ${P}_N${N}scan $m "$RUNS/N$N/$m/$QD/r*" $((128 * R)) 1024 "--modes energy"; done
done
for m in m2 poly minf; do
  add ${P}_N1500q $m "$RUNS/N1500/$m/$QD/r*" 16384 512 "--modes sparse --k 120"
  add ${P}_N1500 $m "$RUNS/N1500/$m/t*" 128 128 "--modes dense"
done
for ms in cg sd lbfgs; do add ${P}_min_$ms minf "$RUNS/N1500/minf/${QD}_$ms/r*" 16384 512 "--modes sparse --k 120"; done
for T in 0.06 0.08 0.2 1.0; do
  add ${P}_Tp${T}q_N1500 minf "$RUNS/Tp$T/minf/$QD/r*" 16384 512 "--modes sparse --k 120"
  add ${P}_Tp${T}_N1500 minf "$RUNS/Tp$T/minf/t*" 128 128 "--modes dense"
done
echo "$(grep -c . $J) part jobs in $J, $(grep -c . $F) final jobs in $F"
