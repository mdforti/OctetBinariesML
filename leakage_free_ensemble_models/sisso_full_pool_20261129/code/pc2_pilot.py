"""Finite CPU-only runtime/memory pilot; no production launch or model selection."""
from pathlib import Path
import concurrent.futures as cf
import hashlib,json,os,shutil,signal,subprocess,sys,threading,time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
CODE=ROOT/'code'
RUNTIME=ROOT/'runtime/sisso126_cpu/bin/python'
RESULTS=ROOT/'pilot_results'
SCRATCH=ROOT/'pilot_scratch'
RESULTS.mkdir(exist_ok=True);SCRATCH.mkdir(exist_ok=True)
PROTOCOL=json.loads((CODE/'PROTOCOL.json').read_text())
TASKS=json.loads((CODE/'PILOT_TASKS.json').read_text())
EXPECTED=json.loads((CODE/'EXPECTED_REPRODUCTIONS.json').read_text())
STOP=threading.Event();LOCK=threading.Lock();ACTIVE={};RECORDS=[]
CORES=sorted(os.sched_getaffinity(0));WIDTH=4
assert len(CORES)>=24,CORES
GROUPS=[CORES[i:i+WIDTH] for i in range(0,24,WIDTH)]

def save():
    content=dict(host=os.uname().nodename,job_id=os.environ.get('SLURM_JOB_ID'),
        protocol_sha256=PROTOCOL['scientific_protocol_sha256'],records=RECORDS,
        allocation_cpus=CORES,threads_per_search=WIDTH,CPU_only=True,
        production_submitted=False,state='cancelled' if STOP.is_set() else 'running')
    tmp=RESULTS/'pilot_progress.tmp.json';tmp.write_text(json.dumps(content,indent=2)+'\n')
    tmp.replace(RESULTS/'pilot_progress.json')

def cancel(sig,frame):
    STOP.set()
    for process in list(ACTIVE.values()):
        if process.poll() is None:
            try:os.killpg(process.pid,signal.SIGTERM)
            except ProcessLookupError:pass
signal.signal(signal.SIGTERM,cancel);signal.signal(signal.SIGINT,cancel)

def one(item):
    name,slot=item
    if STOP.is_set():raise RuntimeError('Pilot cancelled')
    folder=SCRATCH/name;folder.mkdir(exist_ok=True)
    source=folder/'INPUT.json';shutil.copy2(ROOT/'pilot_inputs'/f'{name}.json',source)
    env=os.environ.copy()
    for key in list(env):
        if key.startswith(('PMI_','PMIX_','OMPI_COMM_WORLD_')):env.pop(key,None)
    env.update(OMP_NUM_THREADS=str(WIDTH),OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
        NUMEXPR_NUM_THREADS='1',PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1')
    env.pop('PYTHONPATH',None)
    command=['taskset','-c',','.join(map(str,GROUPS[slot])),str(RUNTIME),'-u',str(CODE/'native_sisso.py'),
             '--input',str(source),'--output',str(folder/'RESULT.json')]
    started=time.monotonic()
    with (folder/'native.log').open('w') as log:
        process=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        with LOCK:ACTIVE[name]=process
        while process.poll() is None:
            if STOP.wait(1):
                try:os.killpg(process.pid,signal.SIGTERM)
                except ProcessLookupError:pass
                try:process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid,signal.SIGKILL);process.wait()
        with LOCK:ACTIVE.pop(name,None)
    if process.returncode:
        raise RuntimeError(name+' native exit '+str(process.returncode)+'; '+(folder/'native.log').read_text()[-4000:])
    result=json.loads((folder/'RESULT.json').read_text())
    assert result['scientific_protocol_sha256']==PROTOCOL['scientific_protocol_sha256']
    assert not result['outer_test_targets_loaded'] and not result['fixed70_30_used']
    assert result['supplied_native_validation_rows']==0 and result['supplied_native_outer_test_rows']==0
    for dim in ('2','3'):
        outcome=result['dimensions'][dim];assert outcome['passed'],(name,dim,outcome)
        assert outcome['model']['features']==json.loads(source.read_text())['features']
        if name in EXPECTED:
            original=EXPECTED[name][dim]
            for key in ['prediction','score']:
                np.testing.assert_allclose(outcome[key],original[key],rtol=2e-7,atol=2e-9)
            np.testing.assert_allclose(outcome['calibration']['calibration_scale'],original['calibration_scale'],rtol=2e-7,atol=2e-9)
    destination=RESULTS/f'{name}.json';shutil.copy2(folder/'RESULT.json',destination)
    inp=json.loads(source.read_text())
    record=dict(name=name,seconds=time.monotonic()-started,native_seconds=result['elapsed_seconds'],
        peak_rss_kib=result['peak_rss_kib'],features=len(inp['features']),dataset=result['dataset'],
        level=result['level'],scope=inp['input_scope'],both_dimensions_passed=True,
        original_reproduced=name in EXPECTED,result_sha256=hashlib.sha256(destination.read_bytes()).hexdigest())
    shutil.rmtree(folder)
    with LOCK:
        RECORDS.append(record);save();print(json.dumps(record),flush=True)
    return record

def checked_one(item):
    try:return one(item)
    except BaseException:
        cancel(signal.SIGTERM,None)
        raise

def main():
    for name,digest in PROTOCOL['code_source_sha256'].items():
        assert hashlib.sha256((CODE/name).read_bytes()).hexdigest()==digest,name
    # Original restricted members test the deployment; they are not production results.
    with cf.ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(checked_one,[(name,i) for i,name in enumerate(TASKS['controls'])]))
    assert not STOP.is_set()
    with cf.ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(checked_one,[(name,i) for i,name in enumerate(TASKS['full_pool'])]))
    assert len(RECORDS)==8 and not ACTIVE
    report=dict(passed=True,host=os.uname().nodename,job_id=os.environ.get('SLURM_JOB_ID'),
        protocol_sha256=PROTOCOL['scientific_protocol_sha256'],records=RECORDS,
        all_native_processes_exited=True,CPU_only=True,production_submitted=False,
        limitation='Six full-pool split-0/member-0 timing cases, not a performance-selection study')
    (RESULTS/'PILOT_PASSED.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Finite pilot complete; every native process exited',flush=True)

if __name__=='__main__':
    try:main()
    except BaseException:
        cancel(signal.SIGTERM,None)
        for process in list(ACTIVE.values()):
            try:process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid,signal.SIGKILL);process.wait()
        raise
