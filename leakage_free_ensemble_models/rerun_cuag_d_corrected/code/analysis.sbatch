#!/bin/bash
#SBATCH --job-name=oct_cuag_analysis
#SBATCH --partition=think_cpu_filler,fat_cpu_filler
#SBATCH --account=drautrmy_0001
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-cpu=2000M
#SBATCH --time=02:00:00
#SBATCH --output=/lustre/kumarrn7/octet_cuag_d_corrected_20261117/logs/%x_%j.out
source /etc/profile
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
RPI_PROJECT=/home/kumarrn7/Projects/2025_octetbinaryiesml_orbital_cpu
RPI_OUTPUT=/lustre/kumarrn7/octet_cuag_d_corrected_20261117
RPI_CODE="$RPI_PROJECT/leakage_free_ensemble_models/rerun_cuag_d_corrected/code"
export OCTET_REPO_ROOT="$RPI_PROJECT"
cd "$RPI_PROJECT"
srun --cpu-bind=cores "$RPI_PROJECT/env/bin/python" -B -u "$RPI_CODE/analyze_rpi.py" --root "$RPI_OUTPUT" --workers "$SLURM_CPUS_PER_TASK" --mode all
