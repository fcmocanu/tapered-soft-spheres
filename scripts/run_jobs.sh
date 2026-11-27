#!/bin/bash
# Run a job file (one shell command per line, '#' comments) on NPROC cores, with a log per job
# and a status table, so failures are visible in the morning.
#   scripts/run_jobs.sh --check                  preflight + 2-minute smoke test (IS and dynamics)
#   scripts/run_jobs.sh JOBFILE [NPROC]          run (default NPROC = 6); rerun to retry: jobs that
#                                                finished OK are skipped, the drivers resume
#   scripts/run_jobs.sh --status JOBFILE         done / failed / running, with the tail of failed logs
# Needs LMP (path to the lmp binary) and the pss conda env. Logs: runs/logs/<jobfile>/<n>.log
set -u
cd "$(dirname "$0")/.."
ROOT=$(pwd)

preflight() {
  local ok=1
  if [ -z "${LMP:-}" ] || [ ! -x "$LMP" ]; then echo "FAIL: LMP is not set to an executable (LMP='${LMP:-}')"; ok=0
  else
    for st in lj/polysoft lj/msoft lj/expsoft; do
      "$LMP" -h 2>/dev/null | grep -q "$st" || { echo "FAIL: $LMP has no pair style $st (rebuild with pss/lammps/src)"; ok=0; }
    done
    "$LMP" -h 2>/dev/null | grep -q "swap/poly" || { echo "FAIL: $LMP has no fix swap/poly"; ok=0; }
    "$LMP" -h 2>/dev/null | grep -q "temp/csvr" || { echo "FAIL: $LMP has no fix temp/csvr (PKG_EXTRA-FIX)"; ok=0; }
  fi
  python3 -c "import numpy, scipy, scipy.sparse.linalg, sympy" 2>/dev/null || { echo "FAIL: python3 lacks numpy/scipy/sympy (conda activate pss)"; ok=0; }
  PYTHONPATH=$ROOT python3 -c "import dynamics" 2>/dev/null || { echo "FAIL: dynamics package does not import"; ok=0; }
  for f in scripts/make_is_ckpt.sh scripts/make_dyn.sh scripts/requench.sh scripts/dyn_jobs.py inputs/in.dyn tools/quench_lbfgs.py; do
    [ -f $f ] || { echo "FAIL: $f missing (extract the latest pss tgz in the repo root)"; ok=0; }; done
  grep -q maxiter inputs/in.quench || { echo "FAIL: inputs/in.quench is the old version (no maxiter)"; ok=0; }
  [ $ok = 1 ] && echo "preflight OK (LMP=$LMP, python3=$(command -v python3))"
  [ $ok = 1 ]
}

if [ "${1:-}" = --check ]; then
  preflight || exit 1
  T=$(mktemp -d "$ROOT/runs/smoke.XXXX" 2>/dev/null || { mkdir -p runs; mktemp -d "$ROOT/runs/smoke.XXXX"; })
  echo "smoke test in $T (about 1-2 minutes)"
  if MAXITER=20000 scripts/make_is_ckpt.sh minf 500 0.3 1 2 5 5 $T/is 7 > $T/is.log 2>&1 \
     && [ "$(ls $T/is/IS_*.dump 2>/dev/null | wc -l)" = 2 ]; then echo "  IS pipeline OK: $(tail -1 $T/is/is_results.txt)"
  else echo "  IS pipeline FAILED; see $T/is.log and $T/is/log.*"; exit 1; fi
  if NTW=4 NTAU=20 TMAX=4 KEEP_DUMP=1 scripts/make_dyn.sh m2 500 0.3 md 1 5 $T/dyn 7 > $T/dyn.log 2>&1 && [ -f $T/dyn/s.fs.av ]; then
    echo "  dynamics pipeline OK: $(grep -o 'tau_alpha=[^ ]*' $T/dyn/fs.log)"
  else echo "  dynamics pipeline FAILED; see $T/dyn.log and $T/dyn/log.*"; exit 1; fi
  # the same run in restartable pieces of 2 tau (200 steps): stopped after two pieces with the third piece left
  # half-written (as when a job is killed at its wall time), then resumed
  seg() { NTW=4 NTAU=20 TMAX=4 KEEP_DUMP=1 SEG_TAU=2 scripts/make_dyn.sh m2 500 0.3 md 1 5 $T/seg 7 >> $T/seg.log 2>&1; }
  SEG_STOP=2 seg; rc=$?
  if [ $rc = 2 ] && [ -f $T/seg/s_ckpt_400.data ] && head -c 5000 $T/dyn/s.dump > $T/seg/s.dump.400 \
     && echo x > $T/seg/s_ckpt.tmp && seg && [ -f $T/seg/s.fs.av ] && [ "$(ls $T/seg/log.prod.* | wc -l)" = 3 ] \
     && python3 tools/check_pieces.py $T/dyn/s.dump $T/seg/s.dump 200 > $T/seg.check 2>&1; then
    echo "  restartable pieces OK: $(grep -o 'tau_alpha=[^ ]*' $T/seg/fs.log); $(cat $T/seg.check)"
  else echo "  restartable pieces FAILED; see $T/seg.log, $T/seg.check and $T/seg/log.*"; exit 1; fi
  rm -rf "$T"; echo "smoke test passed"; exit 0
fi

if [ "${1:-}" = --status ]; then
  J=$2; L=runs/logs/$(basename "$J" .txt); n=$(grep -cv '^\s*\(#\|$\)' "$J")
  ok=$(awk '$2 == 0' $L/status 2>/dev/null | cut -d' ' -f1 | sort -u | wc -l)
  fail=$(awk '$2 != 0' $L/status 2>/dev/null | cut -d' ' -f1 | sort -u | while read k; do
         awk -v k=$k '$1 == k {s = $2} END {if (s != 0) print k}' $L/status; done)
  run=$(ls $L/*.running 2>/dev/null | wc -l)
  echo "$J: $n jobs, $ok done, $(echo "$fail" | grep -c .) failed, $run running"
  for k in $fail; do echo "--- job $k: $(grep -v '^\s*\(#\|$\)' "$J" | sed -n ${k}p)"; tail -5 $L/$k.log; done
  exit 0
fi

if [ "${1:-}" = --one ]; then            # internal: run job number $3 of file $2
  J=$2; k=$3; L=runs/logs/$(basename "$J" .txt)
  awk -v k=$k '$1 == k && $2 == 0 {f = 1} END {exit !f}' $L/status 2>/dev/null && exit 0
  line=$(grep -v '^\s*\(#\|$\)' "$J" | sed -n ${k}p)
  touch $L/$k.running; t0=$(date +%s)
  bash -c "$line" > $L/$k.log 2>&1; rc=$?
  echo "$k $rc $(( $(date +%s) - t0 ))s $(date -u +%FT%TZ)" >> $L/status; rm -f $L/$k.running
  exit 0
fi

J=${1:?usage: $0 JOBFILE [NPROC] | --check | --status JOBFILE}; P=${2:-6}
[ -s "$J" ] || { echo "no job file $J (or it is empty): run the matching scripts/jobs_*.sh first"; exit 1; }
preflight || exit 1
L=runs/logs/$(basename "$J" .txt); mkdir -p $L; rm -f $L/*.running
n=$(grep -cv '^\s*\(#\|$\)' "$J")
echo "$(date -u +%FT%TZ) running $n jobs from $J on $P cores; logs in $L"
seq 1 $n | xargs -P $P -I{} "$0" --one "$J" {}
echo "$(date -u +%FT%TZ) finished"; "$0" --status "$J"
