#!/bin/bash
#SBATCH --job-name=oct_cuag_corrected
#SBATCH --partition=think_cpu_filler,fat_cpu_filler
#SBATCH --account=drautrmy_0001
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=48
#SBATCH --mem-per-cpu=3000M
#SBATCH --time=03:00:00
#SBATCH --signal=B:USR1@150
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/lustre/kumarrn7/octet_cuag_d_corrected_20261117/logs/%x_%j.out
source /etc/profile
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
RPI_PROJECT=/home/kumarrn7/Projects/2025_octetbinaryiesml_orbital_cpu
RPI_OUTPUT=/lustre/kumarrn7/octet_cuag_d_corrected_20261117
RPI_CODE="$RPI_PROJECT/leakage_free_ensemble_models/rerun_cuag_d_corrected/code"
RPI_PYTHON="$RPI_PROJECT/env/bin/python"
export OCTET_REPO_ROOT="$RPI_PROJECT"
export OCTET_SISSO_PYTHON="$RPI_PROJECT/sisso_env/bin/python"
cd "$RPI_PROJECT"
test -x "$RPI_PYTHON"
test -x "$OCTET_SISSO_PYTHON"
RPI_DATASET="${1:?D1 or D2 required}"
RPI_SHARD="${2:?shard required}"
trap 'if scontrol requeue "$SLURM_JOB_ID"; then exit 0; else echo RPI_REQUEUE_FAILED >&2; exit 75; fi' USR1
srun --cpu-bind=cores "$RPI_PYTHON" -u "$RPI_CODE/rpi_worker.py" --workers "$SLURM_CPUS_PER_TASK" \
  --tasks "$RPI_CODE/TASKS_${RPI_DATASET}.json" --output "$RPI_OUTPUT" \
  --dataset "$RPI_DATASET" --job-shard "$RPI_SHARD" --job-shards 5 &
RPI_STEP_PID=$!
wait "$RPI_STEP_PID"
