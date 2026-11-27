#!/bin/bash
# For the cluster (10 Oct): one chunk per node, see scripts/run_chunk.sbatch.
# Split a job list into NCHUNKS contiguous pieces, one per node: runs/<list>_c01.txt ... runs/<list>_cNN.txt.
# Contiguous, in multiples of 4 lines, because the requench lists are ordered replica by replica with the 4
# trajectories of one replica next to each other, and those 4 jobs append to the same r<r>/is_results.txt:
# keeping them on one node avoids concurrent appends from different nodes on the shared filesystem.
# Chain lists (one job per parent) need no grouping: each chain also keeps a single-writer chain/<snapshot>.results.
# Best use: concatenate every list due to run into one file first, so each node gets a full 76 cores' worth.
# Each chunk is an ordinary job list with its own log directory (runs/logs/<list>_cNN/), so run_jobs.sh on one
# node never touches another node's status or *.running markers.
# Usage: scripts/split_jobs.sh runs/jobs_X.txt 5
set -eu
J=$1; C=$2
n=$(grep -cv '^\s*\(#\|$\)' "$J")
per=$(( ( (n + C - 1) / C + 3 ) / 4 * 4 ))            # lines per chunk, rounded up to a multiple of 4
grep -v '^\s*\(#\|$\)' "$J" | split -l $per -d -a 2 --numeric-suffixes=1 --additional-suffix=.txt - "${J%.txt}_c"
ls "${J%.txt}"_c*.txt | while read f; do echo "$(grep -c . $f) jobs  $f"; done
