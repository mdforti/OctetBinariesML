#!/bin/bash
#SBATCH --job-name=octsp_D1_balanced
#SBATCH --partition=think_cpu_filler,fat_cpu_filler
#SBATCH --account=drautrmy_0001
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=48
#SBATCH --mem-per-cpu=3000M
#SBATCH --time=00:45:00
#SBATCH --signal=B:USR1@120
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/lustre/kumarrn7/octet_orbital_common33_20261110/logs/%x_%j.out

source /etc/profile
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
KRR_PROJECT=/home/kumarrn7/Projects/2025_octetbinaryiesml_orbital_cpu
KRR_OUTPUT=/lustre/kumarrn7/octet_orbital_common33_20261110
KRR_PYTHON="$KRR_PROJECT/env/bin/python"
KRR_WORKER="$KRR_PROJECT/sp_orbital_study/leakage_free_common33/code/balanced_cv_recovery_worker.py"
KRR_SHARD="${1:?job shard required}"
test -x "$KRR_PYTHON"
test -r "$KRR_WORKER"
export MPLCONFIGDIR="${TMPDIR:-/tmp}/octet_balanced_${SLURM_JOB_ID}_${SLURM_PROCID:-0}"
trap 'if scontrol requeue "$SLURM_JOB_ID"; then exit 0; else echo KRR_REQUEUE_FAILED >&2; exit 75; fi' USR1
srun --cpu-bind=cores "$KRR_PYTHON" -u "$KRR_WORKER" --workers "$SLURM_CPUS_PER_TASK" \
    --tasks "$KRR_PROJECT/CV_AUDIT_PARALLEL_TASKS_D1.json" --output "$KRR_OUTPUT" \
    --dataset D1 --job-shard "$KRR_SHARD" --job-shards 10 &
KRR_STEP_PID=$!
wait "$KRR_STEP_PID"
