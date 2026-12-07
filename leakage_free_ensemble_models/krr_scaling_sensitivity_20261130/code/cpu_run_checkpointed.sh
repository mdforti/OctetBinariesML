#!/bin/bash
run_checkpointed() {
    local task_pid task_code cancel_requested=0
    trap 'kill -USR1 "$task_pid" 2>/dev/null || true' USR1
    trap 'cancel_requested=1; kill -TERM "$task_pid" 2>/dev/null || true' TERM INT
    "$@" &
    task_pid=$!
    set +e
    while true; do
        wait "$task_pid"
        task_code=$?
        if [[ "$task_code" -eq 138 ]]; then continue; fi
        if kill -0 "$task_pid" 2>/dev/null; then continue; fi
        break
    done
    set -e
    if [[ "$cancel_requested" -ne 0 ]]; then task_code=143; fi
    if [[ "$task_code" -eq 0 || "$task_code" -eq 75 ]]; then
        local -a continuation_args=(--kind "$OCTET_JOB_KIND" --exit-code "$task_code")
        if [[ "$OCTET_JOB_KIND" == fitting ]]; then continuation_args+=(--rank "$SLURM_ARRAY_TASK_ID"); fi
        if "$CAMPAIGN_PYTHON" "$CAMPAIGN_CODE/continue_pc2.py" "${continuation_args[@]}"; then
            task_code=0
        else
            task_code=$?
        fi
    fi
    if [[ "$cancel_requested" -ne 0 ]]; then task_code=143; fi
    trap - USR1 TERM INT
    return "$task_code"
}
