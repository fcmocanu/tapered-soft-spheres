#!/bin/bash
# Continue one stalled quench of a chain set with its own minimiser and LAMMPS defaults (Felix, 13 Oct: keep the
# default settings, run the stalls some more; the rule of 11 Oct: every minimiser and every set gets the same cap).
# Usage: continue_quench.sh MODEL MS SETDIR R NAME     (one line of runs/jobs_continue.txt, scripts/jobs_continue.sh)
#   SETDIR  a chain set, e.g. runs/preprint/N1500/minf/qc_sd (as the summaries glob it: relative to the repo root)
#   R NAME  the quench (r<k>) and the chain's snapshot name, from its line in SETDIR/chain/NAME.results
# The quench restarts from its stopped configuration for MAXTOTAL - MAXITER more iterations (default 2e6 - 2e5), so
# it ends with the same total cap as a single run with MAXITER = MAXTOTAL would have. The stopped configuration is
# kept as R/IS_NAME.dump.stopped, the continued one replaces R/IS_NAME.dump, and its ISRESULT line goes to
# R/IS_NAME.cont (written last: the job is done when it exists; a rerun starts again from the stopped one).
# The summaries' cached result for this minimum (results/cache/*/<path>.pkl) is deleted, so the next summary run
# recomputes it.
# Optional env: FTOL (1e-10) MAXITER (2e5, the cap the set ran with) MAXTOTAL (2e6) KEEP_LOGS (0) LMP PY
#   L-BFGS runs as LAMMPS min_style lbfgs (lammps/src/min_lbfgs.cpp, the port of tools/quench_lbfgs.py: same iterates
#   to round-off, ~15x faster; Felix, 13 Oct), so LMP must be built with it. LBFGS=python runs tools/quench_lbfgs.py
#   instead; MAXTIME (39600 s = 11 h) then stops it after that wall time with the configuration reached (stop time).
set -e
MODEL=$1; MS=$2; SET=${3%/}; R=$4; NAME=$5
LMP=${LMP:-$HOME/lammps/build/lmp}; PY=${PY:-python3}
FTOL=${FTOL:-1e-10}; MAXITER=${MAXITER:-200000}; MAXTOTAL=${MAXTOTAL:-2000000}; MAXTIME=${MAXTIME:-39600}
PSS=$(cd "$(dirname "$0")/.." && pwd)
case $MODEL in poly) ST=lj/polysoft;; m2) ST=lj/msoft;; minf) ST=lj/expsoft;; esac
D=$SET/$R; A=$(cd "$SET" && pwd)
[ -f "$D/IS_$NAME.cont" ] && exit 0
[ -f "$D/IS_$NAME.dump" ] && [ -f "$SET/chain/$NAME.data" ] || { echo "missing $D/IS_$NAME.dump or $SET/chain/$NAME.data"; exit 1; }
[ -f "$D/IS_$NAME.dump.stopped" ] || cp -p "$D/IS_$NAME.dump" "$D/IS_$NAME.dump.stopped"
key=$(echo "$D/IS_$NAME.dump" | sed 's#/#%#g')      # the summaries' cache name (is_summary.py, relative path)
more=$((MAXTOTAL - MAXITER)); lms=$MS; [ "$MS" = lbfgs ] && [ "${LBFGS:-lammps}" = python ] && lms=none
[ "$lms" = lbfgs ] && ! $LMP -h | grep -qw lbfgs && { echo "$LMP has no min_style lbfgs: build it with lammps/src/min_lbfgs.*"; exit 1; }
(
  cd "$D"
  $LMP -in $PSS/inputs/in.continue -var style $ST -var data "$A/chain/$NAME.data" -var dump IS_$NAME.dump.stopped \
       -var ms $lms -var ftol $FTOL -var maxiter $more -var out tmpc_$NAME.dump -log log.cont_$NAME -screen none
  if [ "$lms" = none ]; then
    res=$($PY $PSS/tools/quench_lbfgs.py $MODEL tmpc_$NAME.dump.data tmpc_$NAME.lbfgs --ftol $FTOL --maxiter $more --maxtime $MAXTIME)
    mv tmpc_$NAME.lbfgs IS_$NAME.dump
  else
    res=$(grep ISRESULT log.cont_$NAME | tail -1); mv tmpc_$NAME.dump IS_$NAME.dump
  fi
  rm -f tmpc_$NAME.dump.data tmpc_$NAME.dump
  [ "${KEEP_LOGS:-0}" = 1 ] || rm -f log.cont_$NAME
  rm -f "$PSS"/results/cache/*/"$key".pkl
  echo "$R $NAME $res" > IS_$NAME.cont
)
