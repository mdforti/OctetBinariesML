#!/bin/bash
#SBATCH --job-name=oct_krr_scale_gate
#SBATCH --account=hpc-prf-acetms
#SBATCH --partition=normal
#SBATCH --chdir=/scratch/hpc-prf-acetms/hpcroku/octet_krr_scaling_20261130
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8000M
#SBATCH --output=/scratch/hpc-prf-acetms/hpcroku/octet_krr_scaling_20261130/logs/gate_%j.out
set -euo pipefail
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OCTET_EXECUTION_SHA256=34110828ccb6cc4b9cc54afd2073e00d684100ea0fa9b289f0c767913de78b76
unset PYTHONPATH
srun --cpu-bind=cores /scratch/hpc-prf-acetms/hpcroku/octet_krr_scaling_20261130/runtime/common33/bin/python -u /scratch/hpc-prf-acetms/hpcroku/octet_krr_scaling_20261130/code/gate.py
