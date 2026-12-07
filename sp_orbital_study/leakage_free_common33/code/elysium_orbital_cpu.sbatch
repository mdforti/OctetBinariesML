#!/bin/bash
#SBATCH --job-name=octet_orbital
#SBATCH --partition=cpu
#SBATCH --account=drautrmy_0001
#SBATCH --qos=normal
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=48
#SBATCH --mem-per-cpu=3000M
#SBATCH --time=2-00:00:00
#SBATCH --output=/lustre/kumarrn7/octet_orbital_common33_20261110/logs/%x_%j.out

source /etc/profile
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
KRR_PROJECT=/home/kumarrn7/Projects/2025_octetbinaryiesml_orbital_cpu
KRR_OUTPUT=/lustre/kumarrn7/octet_orbital_common33_20261110
KRR_PYTHON="$KRR_PROJECT/env/bin/python"
KRR_WORKER="$KRR_PROJECT/sp_orbital_study/leakage_free_common33/code/elysium_orbital_worker.py"
test -x "$KRR_PYTHON"
test -r "$KRR_WORKER"
export MPLCONFIGDIR="${TMPDIR:-/tmp}/octet_mpl_${SLURM_JOB_ID}_${SLURM_PROCID:-0}"
if [[ "${1:-}" == gate ]]; then
    srun --cpu-bind=cores "$KRR_PYTHON" -u "$KRR_WORKER" --gate --workers "$SLURM_CPUS_PER_TASK" --tasks "$KRR_PROJECT/GATE_TASKS.json" --output "$KRR_OUTPUT"
else
    KRR_DATASET="${1:?D1 or D2 required}"
    KRR_JOB_SHARD="${2:?job shard required}"
    KRR_TASKS="$KRR_PROJECT/TASKS_${KRR_DATASET}.json"
    KRR_READY="$KRR_PROJECT/HANDOFF_READY_${KRR_DATASET}.json"
    KRR_DEADLINE=$((SECONDS + 1200))
    while [[ ! -f "$KRR_READY" ]]; do
        if (( SECONDS >= KRR_DEADLINE )); then
            echo "Checkpoint handoff timed out before fitting; saved work is retained" >&2
            exit 125
        fi
        sleep 5
    done
    if [[ "$SLURM_JOB_PARTITION" == *filler* ]]; then
        # Return to the normal filler queue near the time limit. The same
        # job ID resumes only members missing from durable JSON checkpoints.
        trap 'if scontrol requeue "$SLURM_JOB_ID"; then exit 0; else echo KRR_REQUEUE_FAILED >&2; exit 75; fi' USR1
    fi
    srun --cpu-bind=cores "$KRR_PYTHON" -u "$KRR_WORKER" --workers "$SLURM_CPUS_PER_TASK" --tasks "$KRR_TASKS" --ready "$KRR_READY" --output "$KRR_OUTPUT" --dataset "$KRR_DATASET" --job-shard "$KRR_JOB_SHARD" --job-shards 5 &
    KRR_STEP_PID=$!
    wait "$KRR_STEP_PID"
fi
