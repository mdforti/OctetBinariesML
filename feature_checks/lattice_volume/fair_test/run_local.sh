#!/bin/bash
# Local (aberdeen) run of the GC/GnC fair-test cases D1 Rec4 / D2 Rec6; finished splits (DONE.json) are skipped.
cd /home/storage/fortimtb/CuadernoTrabajo/2025_OctetBinariesML
F=feature_checks/lattice_volume/fair_test; PY=/home/users/fortimtb/.local/micromamba/envs/2025_OctetBinariesML/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cat $F/${TASKS:-tasks_cuag_geom.txt} | xargs -P ${NPAR:-16} -L 1 sh -c \
  "$PY $F/code/fast_variant.py --pkg leakage_free_ensemble_models --source rk --redo-sfs --fix-rpi \
     --out $F/results/\$0 --repo $F/data/\$0 --jobs $F/jobs_\$0.txt --lines \$1-\$1 >> $F/slurm_logs/local_\$0.log 2>&1"
echo "finished: $(find $F/results/GC $F/results/GnC -name DONE.json | wc -l) DONE"
