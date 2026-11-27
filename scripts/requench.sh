#!/bin/bash
# Quench an existing set of equilibrium snapshots with a chosen minimiser (paper Fig. 8).
# Every minimiser gets the same 100 MD steps (same fresh velocities and thermostat seed per snapshot), so the
# comparison is paired: the same parents, the same pre-quench configurations.
# Usage: requench.sh MODEL T MINSTYLE OUTDIR SNAPSHOT [SNAPSHOT ...]
#   MINSTYLE  fire | cg | sd | quickmin | hftn (LAMMPS) | lbfgs (tools/quench_lbfgs.py)
# Optional env: SEED (4242) NMD (100) DT (0.01) FTOL (1e-10) MAXITER (200000) KEEP_LOGS (0) LMP PY CHAIN K0
# Output: OUTDIR/IS_<snapshot>.dump (+ is_results.txt), readable by analysis/is_summary.py.
# CHAIN=R: successive quenches (the preprint's protocol as Felix recalls it, 10 Oct): for each snapshot, R quenches
#   k = 1..R, quench k starting from the configuration at the end of quench k-1's MD segment (not from its minimum),
#   with fresh velocities every segment, so the R quenches sample one T trajectory every NMD steps. Quench k goes to
#   OUTDIR/r<k>/IS_<snapshot>.dump (the layout of the replica sets); the end of the last finished segment is kept in
#   OUTDIR/chain/ so a stopped chain resumes; chain/<snapshot>.results repeats its ISRESULT lines with one writer per
#   file (r<k>/is_results.txt gets lines from every parent's job, possibly from different cluster nodes). Seeds SEED + 1000 k + 7 i (i = K0 + position of the snapshot in the
#   argument list), so quench 1 of a chain is replica r1 of jobs_requench.sh (same start, same velocities).
set -e
MODEL=$1; T=$2; MS=$3; OUT=$4; shift 4
LMP=${LMP:-$HOME/lammps/build/lmp}; PY=${PY:-python3}
SEED=${SEED:-4242}; NMD=${NMD:-100}; DT=${DT:-0.01}; FTOL=${FTOL:-1e-10}; MAXITER=${MAXITER:-200000}
PSS=$(cd "$(dirname "$0")/.." && pwd)
case $MODEL in poly) ST=lj/polysoft;; m2) ST=lj/msoft;; minf) ST=lj/expsoft;; esac
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)     # absolute: LAMMPS runs inside the output directories

quench() {     # quench SNAP DIR NAME SEED [MDOUT]: one quench of SNAP into DIR/IS_NAME.dump (+ DIR/is_results.txt)
  local snap=$1 dir=$2 name=$3 seed=$4 mdout=${5:-none} dump=$2/IS_$3.dump res
  local lms=$MS; [ "$MS" = lbfgs ] && lms=none
  mkdir -p "$dir"
  ( cd "$dir" && $LMP -in $PSS/inputs/in.quench -var style $ST -var snap "$snap" -var T $T \
      -var seed $seed -var out tmp_${name}.dump -var dt $DT -var nmd $NMD -var mdout $mdout -var wmd $([ $mdout = none ] && echo 0 || echo 1) \
      -var ftol $FTOL -var maxiter $MAXITER -var minstyle $lms -log log.quench_${name} -screen none )
  if [ "$MS" = lbfgs ]; then
    res=$($PY $PSS/tools/quench_lbfgs.py $MODEL "$dir/tmp_${name}.dump.data" "$dir/tmp_${name}.lbfgs" --ftol $FTOL --maxiter $MAXITER)
    mv "$dir/tmp_${name}.lbfgs" "$dump"
  else
    mv "$dir/tmp_${name}.dump" "$dump"; res=$(grep ISRESULT $dir/log.quench_${name} | tail -1)
  fi
  echo "$name $res" >> "$dir/is_results.txt"
  [ -n "${RESLOG:-}" ] && echo "r${dir##*/r} $name $res" >> "$RESLOG"   # single-writer copy (chain mode)
  rm -f "$dir/tmp_${name}.dump.data" "$dir/tmp_${name}.dump"
  [ "${KEEP_LOGS:-0}" = 1 ] || rm -f "$dir/log.quench_${name}"      # ISRESULT is kept in is_results.txt
}

k=${K0:-0}
for snap in "$@"; do
  k=$((k + 1))
  snap=$(cd "$(dirname "$snap")" && pwd)/$(basename "$snap")
  name=$(basename "$(dirname "$snap")")_$(basename "$snap" .data)
  if [ -z "${CHAIN:-}" ]; then
    [ -f "$OUT/IS_${name}.dump" ] || quench "$snap" "$OUT" $name $((SEED + 7 * k))
    continue
  fi
  C=$OUT/chain; mkdir -p $C
  done_k=$(cat $C/$name.k 2>/dev/null || echo 0)
  for j in $(seq $((done_k + 1)) $CHAIN); do
    start=$snap; [ $j -gt 1 ] && start=$C/$name.data
    rm -f "$OUT/r$j/IS_${name}.dump"
    RESLOG=$C/$name.results quench "$start" "$OUT/r$j" $name $((SEED + 1000 * j + 7 * k)) $C/$name.next.data
    mv $C/$name.next.data $C/$name.data; echo $j > $C/$name.k
  done
done
