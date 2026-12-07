"""Reproduce the interrupted CV audit using the unchanged frozen fitting code."""
import json,os,sys,time,traceback
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
import run_orbital as r
p=r.protocol();r.initialize_worker('D1',p)
started=time.monotonic();task=('sp',8,103,1)
try:
    returned,result=r.task_worker(task)
    value=dict(state='passed_on_replay',candidate=result['candidate'],selected_features=result['selected'].tolist())
except AssertionError as exc:
    tb=exc.__traceback__;frame=None
    while tb is not None:
        if tb.tb_frame.f_code.co_name=='fit_member':frame=tb.tb_frame
        tb=tb.tb_next
    if frame is None or 'cv' not in frame.f_locals:raise
    d=frame.f_locals;cv=d['cv'];search=d['search'];reported=-search.cv_results_['mean_test_score']
    c=r.np.ascontiguousarray(cv).mean(axis=1);f=cv.mean(axis=1)
    value=dict(state='reproduced_audit_assertion',selected_features=d['names'],candidate=int(search.best_index_),
        stored_matrix_C_contiguous=bool(cv.flags.c_contiguous),
        sklearn_means=reported.tolist(),original_matrix_means=f.tolist(),contiguous_matrix_means=c.tolist(),
        original_argmin=int(f.argmin()),contiguous_argmin=int(c.argmin()),
        contiguous_means_equal_sklearn=bool(r.np.array_equal(c,reported)),
        max_original_rounding_difference=float(r.np.max(r.np.abs(f-reported))),
        max_contiguous_rounding_difference=float(r.np.max(r.np.abs(c-reported))),
        original_chosen_score=float(f[search.best_index_]),original_minimum=float(f.min()))
value.update(UTC=r.now(),task=list(task),dataset='D1',host=os.uname().nodename,job_id=os.environ.get('SLURM_JOB_ID'),
    elapsed_seconds=time.monotonic()-started,scientific_protocol_sha256=p['protocol_sha256'])
output=Path('/lustre/kumarrn7/octet_orbital_common33_20261110/progress/CV_AUDIT_DIAGNOSIS.json')
r.write(output,value);print(json.dumps(value),flush=True)
