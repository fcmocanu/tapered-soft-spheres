#!/bin/bash
# For the cluster (10 Oct). Fill in the partition and the environment lines once per cluster.
# One node runs one chunk of a job list with scripts/run_jobs.sh (the same runner as on the workstation).
# Submit from the repo root:
#   for f in runs/jobs_X_c*.txt; do sbatch scripts/run_chunk.sbatch $f; done
# Resubmit the same chunk after the 12 h limit: finished jobs are skipped and the drivers resume.
# For memory-heavy jobs use fewer processes per node: NPROC=36 sbatch --export=ALL scripts/run_chunk.sbatch FILE
#SBATCH --job-name=pss
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=76
#SBATCH --time=12:00:00
#SBATCH --partition=FILL_IN          # the free queue's name
#SBATCH --output=runs/logs/slurm_%j.out
set -u
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
# one thread per process: each LAMMPS / numpy process counts as one core (on the workstation a threaded numpy
# next to the runner halved its rate, 8 Oct)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# FILL_IN after the module check: either modules or our own builds
# module load ...
source "$HOME/miniforge3/etc/profile.d/conda.sh" && conda activate pss
export LMP=${LMP:-$HOME/lammps-22Jul2025/build/lmp}
echo "$(date -u +%FT%TZ) node $(hostname) chunk $1 on ${NPROC:-$SLURM_CPUS_PER_TASK} processes"
scripts/run_jobs.sh "$1" "${NPROC:-$SLURM_CPUS_PER_TASK}"
