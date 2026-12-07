#!/bin/bash
#SBATCH -J volfair
#SBATCH -A drautrmy_0001
#SBATCH -p think_cpu_filler
#SBATCH -N 1
#SBATCH -n 192
#SBATCH -t 03:00:00
#SBATCH -o feature_checks/lattice_volume/fair_test/slurm_logs/node-%A_%a.out
# Fair test of the ZB-volume and Cu/Ag fixes: full SFS reselection (algebraic scorer), common33, refit,
# weighting, corrected r_pi. Array task k of N takes every N-th line of tasks_fair.txt (heavy levels first).
# Finished splits (DONE.json) are skipped, so the array can simply be resubmitted.
source /etc/profile
export MAMBA_ROOT_PREFIX=/home/fortimtb/.local/micromamba
eval "$(/home/fortimtb/.local/bin/micromamba shell hook --shell bash)"
micromamba activate 2025_OctetBinariesML
python -c "import sklearn,mlxtend;print(sklearn.__version__,mlxtend.__version__)" || exit 91
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PROJ=$HOME/Projects/2025_OctetBinariesML; F=$PROJ/feature_checks/lattice_volume/fair_test
cd $PROJ
N=${SLURM_ARRAY_TASK_COUNT:-1}; K=${SLURM_ARRAY_TASK_ID:-0}
awk -v n=$N -v k=$K 'NR%n==k' $F/${TASKS:-tasks_fair.txt} | timeout 10500 xargs -P 192 -L 1 sh -c \
  'python '$F'/code/fast_variant.py --pkg '$PROJ'/leakage_free_ensemble_models --source rk --redo-sfs --fix-rpi \
     --out '$F'/results/$0 --repo '$F'/data/$0 --jobs '$F'/jobs_$0.txt --lines $1-$1 >> '$F'/slurm_logs/worker_$0.log 2>&1'
echo "node $K done: $(find $F/results -name DONE.json | wc -l) DONE files in total"
