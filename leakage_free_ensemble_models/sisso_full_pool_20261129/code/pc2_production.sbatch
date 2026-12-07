#!/bin/bash
#SBATCH --job-name=oct_sisso_full
#SBATCH --account=hpc-prf-acetms
#SBATCH --partition=normal
#SBATCH --chdir=/scratch/hpc-prf-acetms/hpcroku/octet_sisso_full_pool_20261129
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --mem=32000M
#SBATCH --array=0-9
#SBATCH --signal=B:USR1@180
#SBATCH --open-mode=append
#SBATCH --output=/scratch/hpc-prf-acetms/hpcroku/octet_sisso_full_pool_20261129/logs/%x_%A_%a.out
# No agent-selected walltime: the submitter supplies PC2's mandatory site DefaultTime.
set -euo pipefail
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OCTET_EXECUTION_SHA256=172a42d423d312c899c0edb5efaf8b49200b2d9c4b688d1714eb53c9ba00c78b
unset PYTHONPATH
export OCTET_JOB_KIND=fitting
SISSO_CODE=/scratch/hpc-prf-acetms/hpcroku/octet_sisso_full_pool_20261129/code
SISSO_PYTHON=/scratch/hpc-prf-acetms/hpcroku/octet_sisso_full_pool_20261129/runtime/sisso126_cpu/bin/python
source "$SISSO_CODE/cpu_run_checkpointed.sh"
run_checkpointed srun --cpu-bind=cores "$SISSO_PYTHON" -u "$SISSO_CODE/full_pool_worker.py" --rank "$SLURM_ARRAY_TASK_ID" --shards 10
