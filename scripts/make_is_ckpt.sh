#!/bin/bash
# Restart-safe inherent-structure generation (checkpointed make_is.sh).
#   ntraj independent swap trajectories, nsnap snapshots each (spacing tsep),
#   each snapshot quenched with in.quench (fresh velocities, NMD MD steps + minimiser MINSTYLE, default CG).
# Can be killed at any time and simply rerun with the same arguments:
#   - a trajectory resumes from its last complete snapshot (or from the
#     post-equilibration checkpoint), losing at most one tsep of sampling;
#   - quenched IS are written atomically and never redone.
# Usage: make_is_ckpt.sh MODEL N T NTRAJ NSNAP TSEP TEQ OUTDIR [SEED0]
# Optional env: RHO (1.0), NORESCALE (0; 1 = diameters not rescaled to <sigma> = 1, the preprint's
#               convention), DT (0.01), TMELT (1.0), NMD (100), MAXITER (minimiser cap, 1000000), LMP,
#               MINSTYLE (cg; fire, sd, quickmin, hftn: any LAMMPS min_style that in.quench accepts;
#               sets made before 9 Nov 2026 used fire)
set -e
MODEL=$1; N=$2; T=$3; NTRAJ=$4; NSNAP=$5; TSEP=$6; TEQ=$7; OUT=$8; SEED0=${9:-1000}
LMP=${LMP:-$HOME/lammps/build/lmp}
RHO=${RHO:-1.0}; NORESCALE=${NORESCALE:-0}; DT=${DT:-0.01}; TMELT=${TMELT:-1.0}; NMD=${NMD:-100}; MAXITER=${MAXITER:-1000000}
MINSTYLE=${MINSTYLE:-cg}
PSS=$(cd "$(dirname "$0")/.." && pwd)
case $MODEL in poly) ST=lj/polysoft;; m2) ST=lj/msoft;; minf) ST=lj/expsoft;; esac
mkdir -p "$OUT"; cd "$OUT"
rm -f ./*.tmp

# a data file is complete if it has the Atoms and Velocities sections in full
valid_data() {
  [ -f "$1" ] || return 1
  local nl; nl=$(wc -l < "$1")
  [ "$nl" -ge $((2 * N + 15)) ] && grep -q "^Velocities" "$1"
}
valid_dump() { [ -f "$1" ] && [ "$(wc -l < "$1")" -eq $((N + 9)) ]; }

for t in $(seq 1 $NTRAJ); do
  seed=$((SEED0 + 100*t))
  pre=traj${t}
  common=(-var style $ST -var T $T -var seed $seed -var tmelt 50 -var teq $TEQ -var tsep $TSEP
          -var nsnap $NSNAP -var out $pre -var dt $DT -var Tmelt $TMELT)

  # highest k such that snapshots 1..k are all complete
  last=0
  for k in $(seq 1 $NSNAP); do
    valid_data ${pre}_snap$(printf %03d $k).data || break
    last=$k
  done

  if [ $last -lt $NSNAP ]; then
    if [ $last -gt 0 ]; then
      echo "$(date -u +%FT%TZ) $pre: resuming from snapshot $last" >> progress.log
      $LMP -in $PSS/inputs/in.sample_ckpt "${common[@]}" -var data none -var resume 1 \
           -var restart ${pre}_snap$(printf %03d $last).data -var kstart $((last + 1)) \
           -log log.sample_${pre}_from$((last + 1)) -screen none
    elif valid_data ${pre}_eq.data; then
      echo "$(date -u +%FT%TZ) $pre: resuming from equilibrated checkpoint" >> progress.log
      $LMP -in $PSS/inputs/in.sample_ckpt "${common[@]}" -var data none -var resume 1 \
           -var restart ${pre}_eq.data -var kstart 1 -log log.sample_${pre}_from1 -screen none
    else
      echo "$(date -u +%FT%TZ) $pre: fresh start" >> progress.log
      python3 $PSS/tools/init_config.py $N $seed init_${pre}.data --rho $RHO $([ "$NORESCALE" = 1 ] && echo --no-rescale) > init_${pre}.txt
      $LMP -in $PSS/inputs/in.sample_ckpt "${common[@]}" -var data init_${pre}.data \
           -log log.sample_${pre} -screen none
    fi
  fi

  for k in $(seq 1 $NSNAP); do
    s=${pre}_snap$(printf %03d $k)
    valid_dump IS_${s}.dump && continue
    rm -f IS_${s}.dump IS_${s}.dump.data
    $LMP -in $PSS/inputs/in.quench -var style $ST -var snap $s.data -var T $T \
         -var seed $((seed + 7*k)) -var out IS_${s}.dump.tmp -var dt $DT -var nmd $NMD -var maxiter $MAXITER -var minstyle $MINSTYLE \
         -log log.quench_${s} -screen none
    mv IS_${s}.dump.tmp.data IS_${s}.dump.data
    mv IS_${s}.dump.tmp IS_${s}.dump
    grep -q "^$s " is_results.txt 2>/dev/null || \
      grep ISRESULT log.quench_${s} | tail -1 | sed "s/^/$s /" >> is_results.txt
  done
  echo "$(date -u +%FT%TZ) $pre: complete" >> progress.log
done
echo done > DONE
