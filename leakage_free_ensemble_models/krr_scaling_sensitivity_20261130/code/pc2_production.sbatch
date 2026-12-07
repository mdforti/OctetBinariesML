#!/bin/bash
#SBATCH --job-name=oct_krr_scaled
#SBATCH --account=hpc-prf-acetms
#SBATCH --partition=normal
#SBATCH --chdir=/scratch/hpc-prf-acetms/hpcroku/octet_krr_scaling_20261130
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --array=0
#SBATCH --signal=B:USR1@180
#SBATCH --open-mode=append
#SBATCH --output=/scratch/hpc-prf-acetms/hpcroku/octet_krr_scaling_20261130/logs/%x_%A_%a.out
# Submit using PC2's mandatory live DefaultTime; checkpoints allow longer campaigns.
set -euo pipefail
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OCTET_EXECUTION_SHA256=34110828ccb6cc4b9cc54afd2073e00d684100ea0fa9b289f0c767913de78b76
export OCTET_INFRASTRUCTURE_SHA256=d86ffa03d4d23a5db7c680f0a2e88c82f63dd5ae2b9ac6c9933cdfe180c2072a
export OCTET_JOB_KIND=fitting
unset PYTHONPATH
CAMPAIGN_CODE=/scratch/hpc-prf-acetms/hpcroku/octet_krr_scaling_20261130/code
CAMPAIGN_PYTHON=/scratch/hpc-prf-acetms/hpcroku/octet_krr_scaling_20261130/runtime/common33/bin/python
source "$CAMPAIGN_CODE/cpu_run_checkpointed.sh"
run_checkpointed srun --cpu-bind=cores "$CAMPAIGN_PYTHON" -u "$CAMPAIGN_CODE/worker.py" --rank "$SLURM_ARRAY_TASK_ID"
