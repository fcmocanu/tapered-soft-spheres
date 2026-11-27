#!/bin/bash
# Generate inherent structures for one model:
#   ntraj independent swap trajectories, nsnap snapshots each (spacing tsep),
#   each snapshot quenched with in.quench (100 MD steps + CG, in.quench's default; FIRE before 9 Nov 2026).
# Usage: make_is.sh MODEL N T NTRAJ NSNAP TSEP TEQ OUTDIR [SEED0]
# Optional env: RHO (default 1.0), DT (MD timestep, default 0.01), TMELT (default 1.0),
#               NMD (plain-MD steps before FIRE, default 100)
set -e
MODEL=$1; N=$2; T=$3; NTRAJ=$4; NSNAP=$5; TSEP=$6; TEQ=$7; OUT=$8; SEED0=${9:-1000}
LMP=${LMP:-$HOME/lammps/build/lmp}
RHO=${RHO:-1.0}; DT=${DT:-0.01}; TMELT=${TMELT:-1.0}; NMD=${NMD:-100}
PSS=$(cd "$(dirname "$0")/.." && pwd)
case $MODEL in poly) ST=lj/polysoft;; m2) ST=lj/msoft;; minf) ST=lj/expsoft;; esac
mkdir -p "$OUT"; cd "$OUT"
for t in $(seq 1 $NTRAJ); do
  seed=$((SEED0 + 100*t))
  pre=traj${t}
  if [ ! -f ${pre}_snap$(printf %03d $NSNAP).data ]; then
    python3 $PSS/tools/init_config.py $N $seed init_${pre}.data --rho $RHO > init_${pre}.txt
    $LMP -in $PSS/inputs/in.sample -var style $ST -var data init_${pre}.data -var T $T \
         -var seed $seed -var tmelt 50 -var teq $TEQ -var tsep $TSEP -var nsnap $NSNAP \
         -var out $pre -var dt $DT -var Tmelt $TMELT -log log.sample_${pre} -screen none
  fi
  for k in $(seq 1 $NSNAP); do
    s=${pre}_snap$(printf %03d $k)
    [ -f IS_${s}.dump ] && continue
    $LMP -in $PSS/inputs/in.quench -var style $ST -var snap $s.data -var T $T \
         -var seed $((seed + 7*k)) -var out IS_${s}.dump -var dt $DT -var nmd $NMD -log log.quench_${s} -screen none
    grep ISRESULT log.quench_${s} | tail -1 | sed "s/^/$s /" >> is_results.txt
  done
done
echo done > DONE
