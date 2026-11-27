#!/bin/bash
# One dynamics sample at one state point: swap equilibration, then MD or swap production on a
# log-spaced dump grid, then F_s(q,t) and MSD with the dynamics package; the dump is deleted.
# Usage: make_dyn.sh MODEL N T MODE TAU_EST TEQ OUTDIR SEED
#   MODE     md | swap
#   TAU_EST  rough tau_alpha of this state (LJ time): sets the grid, origins every TAU_EST,
#            lags up to TMAX*TAU_EST; the run lasts (NTW-1+TMAX)*TAU_EST
#   TEQ      swap equilibration time at T (LJ time), >= 10 swap tau_alpha
# Optional env: RHO (1.0) NORESCALE (0; 1 = diameters not rescaled, the preprint's convention) DT (0.01) NTW (20) NTAU (60) TMAX (20) Q0 (7.0 rho^1/3, the S(q) peak is at 6.85-6.9 at rho = 1) KEEP_DUMP (0)
#               TDAMP (default: 10 for md, 0.1 for swap) LMP PY (python3)
#               SEG_TAU (0): production in pieces of SEG_TAU (LJ time), each ending in a checkpoint
#               s_ckpt_<step>.data, for runs longer than a job's wall time: rerunning the same command continues
#               from the last checkpoint (the piece that was cut off is redone, its frames rewritten). Piece k > 0
#               draws its thermostat noise with seed SEED + 7919 k. The frames are those of the single-piece run.
#               SEG_STOP (0): stop with exit code 2 after this many pieces (tests: a job cut off at its wall time).
# Layout (what plot_dynamics.py reads): runs/dyn/rho<RHO>/<MODE>/<MODEL>/T<T>/s<k>/s.fs.av
# Restart-safe: rerun the same command; finished samples are skipped, an interrupted production
# restarts from the equilibrated checkpoint (or, with SEG_TAU, from the last production checkpoint).
set -e
MODEL=$1; N=$2; T=$3; MODE=$4; TAU=$5; TEQ=$6; OUT=$7; SEED=$8
LMP=${LMP:-$HOME/lammps/build/lmp}; PY=${PY:-python3}
RHO=${RHO:-1.0}; NORESCALE=${NORESCALE:-0}; DT=${DT:-0.01}; NTW=${NTW:-20}; NTAU=${NTAU:-60}; TMAX=${TMAX:-20}
KEEP_DUMP=${KEEP_DUMP:-0}; SEG_TAU=${SEG_TAU:-0}
if [ "$MODE" = swap ]; then TDAMP=${TDAMP:-0.1}; else TDAMP=${TDAMP:-10}; fi
PSS=$(cd "$(dirname "$0")/.." && pwd)
export PYTHONPATH=$PSS${PYTHONPATH:+:$PYTHONPATH}
Q0=${Q0:-$($PY -c "print(round(7.0*$RHO**(1/3), 4))")}
case $MODEL in poly) ST=lj/polysoft;; m2) ST=lj/msoft;; minf) ST=lj/expsoft;;
  *) echo "unknown model $MODEL"; exit 1;; esac
mkdir -p "$OUT"; cd "$OUT"
[ -f DONE ] && exit 0

read DTW TMX <<< $($PY -c "print(max(1,round($TAU/$DT)), max(10,round($TMAX*$TAU/$DT)))")
NRUN=$($PY -m dynamics times $NTW $DTW $NTAU $TMX times.dat)
echo "model=$MODEL N=$N rho=$RHO T=$T mode=$MODE tau_est=$TAU teq=$TEQ seed=$SEED dt=$DT \
ntw=$NTW deltatw=$DTW ntau=$NTAU taumax=$TMX nrun=$NRUN q0=$Q0 tdamp=$TDAMP norescale=$NORESCALE" > params.txt

common=(-var style $ST -var T $T -var teq $TEQ -var mode $MODE -var out s -var dt $DT -var td $TDAMP)
# first piece (or the whole production): from the equilibrated checkpoint, else a fresh start with equilibration
first_piece() {   # extra lammps arguments
  if [ -f s_eq.data ] && grep -q "^Velocities" s_eq.data; then
    $LMP -in $PSS/inputs/in.dyn "${common[@]}" -var seed $SEED "$@" -var data none -var resume 1 -log log.prod -screen none
  else
    $PY $PSS/tools/init_config.py $N $SEED init.data --rho $RHO $([ "$NORESCALE" = 1 ] && echo --no-rescale) > init.txt
    $LMP -in $PSS/inputs/in.dyn "${common[@]}" -var seed $SEED "$@" -var data init.data -log log.dyn -screen none
  fi
}
SEG=$($PY -c "print(max(1, round($SEG_TAU/$DT)) if $SEG_TAU > 0 else 0)")
if [ "$SEG" = 0 ] || [ "$SEG" -ge "$NRUN" ]; then
  first_piece -var times times.dat -var nrun $NRUN
else
  # pieces (s0, s0 + SEG], each written to s.dump.<s0> and ending in s_ckpt_<s0 + SEG>.data
  s0=$(ls s_ckpt_*.data 2>/dev/null | sed 's/^s_ckpt_\([0-9]*\)\.data$/\1/' | sort -n | tail -1)
  s0=${s0:-0}; done_here=0
  while [ "$s0" -lt "$NRUN" ]; do
    n=$(( NRUN - s0 < SEG ? NRUN - s0 : SEG )); e=$(( s0 + n ))
    awk -v s=$s0 '$1 > s' times.dat > times_piece.dat
    piece=(-var times times_piece.dat -var nrun $n -var step0 $s0 -var dumpfile s.dump.$s0 -var final s_ckpt.tmp)
    if [ "$s0" = 0 ]; then first_piece "${piece[@]}"
    else
      $LMP -in $PSS/inputs/in.dyn "${common[@]}" -var seed $(( SEED + 7919 * (s0 / SEG) )) "${piece[@]}" \
        -var data none -var resume 1 -var start s_ckpt_$s0.data -log log.prod.$s0 -screen none
    fi
    mv s_ckpt.tmp s_ckpt_$e.data
    [ "$s0" = 0 ] || rm -f s_ckpt_$s0.data
    s0=$e; done_here=$(( done_here + 1 ))
    if [ "${SEG_STOP:-0}" -gt 0 ] && [ "$done_here" -ge "$SEG_STOP" ] && [ "$s0" -lt "$NRUN" ]; then exit 2; fi
  done
  # all pieces done: one dump in step order, the last checkpoint is the final configuration
  pieces=$(ls s.dump.[0-9]* 2>/dev/null | sort -t. -k3 -n)
  if [ -n "$pieces" ]; then cat $pieces > s.dump.tmp && mv s.dump.tmp s.dump && rm -f $pieces; fi
  cp s_ckpt_$NRUN.data s_final.data
fi

$PY -m dynamics fs  $NTW $DTW $NTAU $TMX $DT s.dump --q0 $Q0 --out s > fs.log
$PY -m dynamics msd $NTW $DTW $NTAU $TMX $DT s.dump --out s >> fs.log
[ "$KEEP_DUMP" = 1 ] || rm -f s.dump
cat fs.log
echo done > DONE
rm -f s_ckpt_*.data times_piece.dat
