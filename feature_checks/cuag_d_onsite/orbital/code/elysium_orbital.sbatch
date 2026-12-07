#!/bin/bash
# Paired avg/sp orbital comparison, corrected Cu/Ag d level: one dataset per 48-core Elysium cpu node.
# Submit from Projects/2025_OctetBinariesML:  sbatch --export=ALL,DATASET=D1 feature_checks/cuag_d_onsite/orbital/code/elysium_orbital.sbatch
# The driver resumes from its HDF5 packages, so a resubmission continues where the last job stopped.
#SBATCH --job-name=orbital_cuag
#SBATCH --partition=cpu
#SBATCH --account=drautrmy_0001
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --time=2-00:00:00
#SBATCH --signal=TERM@900
#SBATCH --output=feature_checks/cuag_d_onsite/orbital/slurm-%x-%j.out
set -euo pipefail
: "${DATASET:?set DATASET=D1 or D2}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PY=$HOME/.local/micromamba/envs/2025_OctetBinariesML/bin/python
DRIVER=feature_checks/cuag_d_onsite/orbital/code/run_orbital_cuag.py
mkdir -p feature_checks/cuag_d_onsite/orbital/results/$DATASET
echo "$(date -u +%FT%TZ) $SLURM_JOB_ID $(hostname) $DATASET 47 workers"
# exec so the driver itself receives SIGTERM 15 min before the time limit and stops cleanly
exec "$PY" -I "$DRIVER" work --dataset "$DATASET" --workers 47 \
    >> feature_checks/cuag_d_onsite/orbital/results/$DATASET/run.log 2>&1
