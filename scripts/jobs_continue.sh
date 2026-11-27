#!/bin/bash
# Write runs/jobs_continue.txt: one scripts/continue_quench.sh line per stalled quench (fmax > FTOL in its chain's
# result line) of every chain set in the figures, so every minimiser and set ends with the same cap of MAXTOTAL
# iterations (Felix, 13 Oct). Largest N first (cost per iteration ~ N), so on each node the longest jobs start first.
# Usage: [RUNS=runs/preprint] [FTOL=1e-10] scripts/jobs_continue.sh
#   then on the cluster, round robin over 5 nodes so every node gets a share of the long ones:
#   awk '{print > sprintf("runs/jobs_continue_c%02d.txt", (NR - 1) % 5 + 1)}' runs/jobs_continue.txt
#   for f in runs/jobs_continue_c0*.txt; do sbatch scripts/run_chunk.sbatch $f; done
# A set's result files may repeat a quench that was redone after a stop; its last line counts.
set -eu
cd "$(dirname "$0")/.."
RUNS=${RUNS:-runs/preprint}; FTOL=${FTOL:-1e-10}; J=runs/jobs_continue.txt
mkdir -p runs; : > $J

add() {        # add MODEL MINIMISER SETDIR
  local m=$1 ms=$2 d=$3 n
  ls $d/chain/*.results > /dev/null 2>&1 || { echo "  no results in $d/chain"; return 0; }
  n=$(cat $d/chain/*.results | awk -v ftol=$FTOL -v pre="scripts/continue_quench.sh $m $ms $d" '
        {for (i = 1; i < NF; i++) if ($i == "fmax") f[$1 " " $2] = $(i + 1)}
        END {for (q in f) if (f[q] + 0 > ftol + 0) {print pre, q; n++}; print n + 0 > "/dev/stderr"}' 2>&1 >> $J)
  echo "  $d: $n stalled"
}

for N in 12000 6000 4500 3000; do add minf fire $RUNS/N$N/minf/qc; done
for m in minf m2 poly; do add $m fire $RUNS/N1500/$m/qc; done
for ms in sd cg lbfgs; do add minf $ms $RUNS/N1500/minf/qc_$ms; done
for T in 0.06 0.08 0.2 1.0; do add minf fire $RUNS/Tp$T/minf/qc; done
echo "$(grep -c . $J) jobs in $J"
