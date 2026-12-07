#!/bin/bash
#SBATCH --job-name=oct_sisso_full_pilot
#SBATCH --account=hpc-prf-acetms
#SBATCH --partition=normal
#SBATCH --chdir=/scratch/hpc-prf-acetms/hpcroku/octet_sisso_full_pool_20261129
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=96000M
#SBATCH --output=/scratch/hpc-prf-acetms/hpcroku/octet_sisso_full_pool_20261129/logs/pilot_%j.out
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
cd /scratch/hpc-prf-acetms/hpcroku/octet_sisso_full_pool_20261129
srun --cpu-bind=cores /scratch/hpc-prf-acetms/hpcroku/octet_sisso_full_pool_20261129/runtime/sisso126_cpu/bin/python -u /scratch/hpc-prf-acetms/hpcroku/octet_sisso_full_pool_20261129/code/pc2_pilot.py
