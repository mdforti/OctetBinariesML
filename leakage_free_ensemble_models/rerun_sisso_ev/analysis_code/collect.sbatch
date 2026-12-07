#!/bin/bash
#SBATCH --job-name=oct_ev_collect
#SBATCH --partition=think_cpu_filler,fat_cpu_filler
#SBATCH --account=drautrmy_0001
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-cpu=2000M
#SBATCH --time=02:00:00
#SBATCH --output=/lustre/kumarrn7/octet_sisso_ev_20261116/logs/%x_%j.out
source /etc/profile
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
SISSO_EV_PROJECT=/home/kumarrn7/Projects/2025_octetbinaryiesml_orbital_cpu
export OCTET_REPO_ROOT="$SISSO_EV_PROJECT"
cd "$SISSO_EV_PROJECT"
srun --cpu-bind=cores "$SISSO_EV_PROJECT/env/bin/python" -B -u \
    "$SISSO_EV_PROJECT/leakage_free_ensemble_models/rerun_sisso_ev/analysis_code/collect.py"
