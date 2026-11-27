#!/bin/bash
# Write runs/jobs_dynprod.txt: Fig. 4 production at rho = 1, N = 1500, three models.
# 7 more samples per state (s2-s8; s1 is the scan sample from night1/night2, same protocol), so 8 per
# state. tau_alpha estimates, run lengths and swap equilibration come from the scan (--from runs/dyn):
# run ~ (NTW - 1 + TMAX) tau = 39 tau, TEQ = max(200, 20 tau_swap(T)). Longest jobs first.
#   MD   T = 0.30 0.25 0.22 0.20 0.18 0.16 0.14 0.12 0.11
#   swap T = 0.20 0.15 0.12 0.10 0.08 0.07 0.06
# Cost ~200-220 core-hours (swap T = 0.06 dominates: ~7 h per poly sample, ~5 h m2, ~1.5 h minf;
# MD T = 0.11 ~3 h per sample). Run with: scripts/run_jobs.sh runs/jobs_dynprod.txt NCORES
cd "$(dirname "$0")/.."
J=runs/jobs_dynprod.txt; mkdir -p runs
{ python3 scripts/dyn_jobs.py --mode swap --T 0.20 0.15 0.12 0.10 0.08 0.07 0.06 --from runs/dyn --first-sample 2 --samples 7
  python3 scripts/dyn_jobs.py --mode md --T 0.30 0.25 0.22 0.20 0.18 0.16 0.14 0.12 0.11 --from runs/dyn --first-sample 2 --samples 7
} > $J.tmp || { echo "dyn_jobs.py failed (is the scan complete in runs/dyn?)"; rm -f $J.tmp; exit 1; }
# merge the two lists, longest (largest tau) first
awk '{for (i = 1; i <= NF; i++) if ($i == "swap" || $i == "md") {print $(i + 1) "\t" $0; next}}' $J.tmp \
  | sort -t$'\t' -k1,1 -g -r | cut -f2- > $J
rm -f $J.tmp
echo "$(grep -c . $J) jobs in $J; first: $(head -1 $J)"
