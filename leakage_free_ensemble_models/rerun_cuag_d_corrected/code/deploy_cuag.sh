#!/bin/bash
# Run on the shared ICAMS home host after an authenticated Elysium session exists.
set -euo pipefail
CUAG_LOCAL=/home/users/kumarrn7/2025_octetbinaryiesml/leakage_free_ensemble_models/rerun_cuag_d_corrected
CUAG_REMOTE=/home/kumarrn7/Projects/2025_octetbinaryiesml_orbital_cpu
ssh -o BatchMode=yes -o ConnectTimeout=12 marauder "rsync -az --exclude=__pycache__ '$CUAG_LOCAL/' 'elysium:$CUAG_REMOTE/leakage_free_ensemble_models/rerun_cuag_d_corrected/'"
ssh -o BatchMode=yes -o ConnectTimeout=12 marauder "ssh -o BatchMode=yes -o ConnectTimeout=12 elysium bash -s" <<'REMOTE'
set -euo pipefail
CUAG_PROJECT=/home/kumarrn7/Projects/2025_octetbinaryiesml_orbital_cpu
CUAG_CODE="$CUAG_PROJECT/leakage_free_ensemble_models/rerun_cuag_d_corrected/code"
CUAG_OUTPUT=/lustre/kumarrn7/octet_cuag_d_corrected_20261117
export OCTET_REPO_ROOT="$CUAG_PROJECT"
export OCTET_SISSO_PYTHON="$CUAG_PROJECT/sisso_env/bin/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
unset PYTHONPATH
cd "$CUAG_PROJECT"
"$CUAG_PROJECT/env/bin/python" -B - "$CUAG_CODE" <<'PY'
import sys,json
sys.path.insert(0,sys.argv[1])
import rpi_common as c
p=c.protocol();assert c.run.versions()==p['versions']
print(json.dumps(dict(remote_protocol_verified=True,protocol_sha256=p['protocol_sha256'],versions=c.run.versions())))
PY
sinfo -h -p think_cpu_filler,fat_cpu_filler -o '%P %a %D %c'
mkdir -p "$CUAG_OUTPUT/logs"
if [ -f "$CUAG_OUTPUT/PIPELINE_SUBMISSION.json" ]; then
    cat "$CUAG_OUTPUT/PIPELINE_SUBMISSION.json"
    exit 0
fi
nohup "$CUAG_PROJECT/env/bin/python" -B -u "$CUAG_CODE/pipeline.py" > "$CUAG_OUTPUT/logs/pipeline.log" 2>&1 < /dev/null &
CUAG_MONITOR_PID=$!
printf 'CUAG_PIPELINE_MONITOR_PID=%s\n' "$CUAG_MONITOR_PID"
REMOTE
