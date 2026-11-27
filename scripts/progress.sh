#!/bin/bash
# One-screen overview of everything running on the workstation:
#   scripts/progress.sh            (or: watch -n 300 scripts/progress.sh)
# For each job file in runs/: done / failed / running / total, average job time so far, and a rough
# time to finish (remaining jobs x average time / cores in use); then the summaries, results/ and load.
cd "$(dirname "$0")/.."
echo "== $(date '+%a %d %b %H:%M')   load: $(cut -d' ' -f1-3 /proc/loadavg)   cores: $(nproc)"
for J in runs/jobs_*.txt; do
  [ -f "$J" ] || continue
  L=runs/logs/$(basename "$J" .txt)
  n=$(grep -cv '^\s*\(#\|$\)' "$J")
  st=$L/status
  ok=0; fail=0; avg=0
  if [ -f $st ]; then
    ok=$(awk '$2 == 0 {d[$1] = 1} END {print length(d)}' $st)
    fail=$(awk '{s[$1] = $2} END {n = 0; for (k in s) if (s[k] != 0) n++; print n}' $st)
    avg=$(awk '$2 == 0 {t += $3; c++} END {if (c) printf "%d", t / c; else print 0}' $st)
  fi
  run=$(ls $L/*.running 2>/dev/null | wc -l)
  alive=$(pgrep -f "run_jobs.sh $J" >/dev/null && echo "runner alive" || echo "no runner")
  left=$((n - ok - fail))
  eta="-"
  if [ "$avg" -gt 0 ] && [ "$run" -gt 0 ] && [ "$left" -gt 0 ]; then
    s=$((left * avg / run)); eta=$(printf "~%dh%02dm" $((s / 3600)) $((s % 3600 / 60)))
  fi
  # the average is only meaningful once a fair number of jobs are done (job lists put the longest first)
  [ "$ok" -lt 10 ] && [ "$left" -gt 0 ] && eta="? (only $ok done; see the job list)"
  [ "$left" -eq 0 ] && eta="finished"
  printf "%-26s %5d/%-5d done  %3d failed  %d running  avg job %s  left %s  (%s)\n" \
    "$(basename $J)" "$ok" "$n" "$fail" "$run" "$( [ $avg -gt 0 ] && printf '%dm' $((avg / 60)) || echo '-')" "$eta" "$alive"
done
# summaries: paper_figures.sh (log runs/summaries.log) or preprint_figures.sh (log runs/preprint_summaries.log)
s_any=0
for S in "paper_figures runs/summaries.log" "preprint_figures runs/preprint_summaries.log"; do
  set -- $S
  if pgrep -f "[${1:0:1}]${1:1}.sh summaries" >/dev/null; then
    s_any=1; echo "summaries ($1): running, now $(grep '^==' $2 2>/dev/null | tail -1 | sed 's/^== is_summary //')"
  fi
done
[ $s_any = 0 ] && echo "summaries: not running"
# what is actually running: one runner per job file, LAMMPS count (should equal the jobs running above,
# more means orphans from an earlier runner), analysis processes
echo "processes: $(pgrep -fc 'scripts/run_jobs.sh runs/') runners, $(pgrep -xc lmp) lmp, $(pgrep -fc 'analysis/.*\.py') analysis"
for J in $(pgrep -af 'scripts/run_jobs.sh runs/' | grep -v -- '--one' | awk '{print $4}' | sort | uniq -d); do
  echo "  WARNING: more than one runner for $J (see pgrep -af run_jobs)"; done
echo "results/: $(ls results/*.npz 2>/dev/null | xargs -n1 basename 2>/dev/null | tr '\n' ' ')"
echo "disk: $(df -h . | awk 'NR == 2 {print $4 " free of " $2}')"
