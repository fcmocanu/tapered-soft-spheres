#!/bin/bash
# Write runs/jobs_dynextra.txt: extra temperatures for Fig. 4 so that both branches cover the
# preprint's range roughly evenly in 1/T (spacing <~ 1 in 1/T), on top of jobs_dynprod.txt:
#   MD   T = 1.0, 0.7, 0.5, 0.4 (onset and first decade), 0.13, and 0.10 (lowest MD point)
#   swap T = 0.6, 0.4, 0.3, 0.25, 0.17, 0.135, 0.11, 0.09, 0.075, 0.065
# Combined with the running production: MD 15 temperatures (1/T = 1-10), swap 17 (1/T = 1.7-16.7).
# Samples: S (default 4) per state; MD T = 0.10 separately with S10 (default 2), its samples are
# ~8-17 h each (tau_alpha ~ 1.5-3e3 extrapolated). tau estimates are extrapolated from runs/dyn.
# Cost with the defaults: ~40 core-hours + MD 0.10 ~50-100. Run after (or beside) jobs_dynprod:
#   S=4 S10=2 bash scripts/jobs_dynextra.sh; scripts/run_jobs.sh runs/jobs_dynextra.txt NCORES
cd "$(dirname "$0")/.."
S=${S:-4}; S10=${S10:-2}; J=runs/jobs_dynextra.txt; mkdir -p runs
{ python3 scripts/dyn_jobs.py --mode md --T 1.0 0.7 0.5 0.4 0.13 --from runs/dyn --samples $S
  python3 scripts/dyn_jobs.py --mode md --T 0.10 --from runs/dyn --samples $S10
  python3 scripts/dyn_jobs.py --mode swap --T 0.6 0.4 0.3 0.25 0.17 0.135 0.11 0.09 0.075 0.065 --from runs/dyn --samples $S
} > $J.tmp || { echo "dyn_jobs.py failed"; rm -f $J.tmp; exit 1; }
awk '{for (i = 1; i <= NF; i++) if ($i == "swap" || $i == "md") {print $(i + 1) "\t" $0; next}}' $J.tmp \
  | sort -t$'\t' -k1,1 -g -r | cut -f2- > $J
rm -f $J.tmp
echo "$(grep -c . $J) jobs in $J; first: $(head -1 $J)"
