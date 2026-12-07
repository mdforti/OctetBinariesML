"""Checkpointed SISSO-only searches on every eligible primary input.

No KRR model, SFS list or outer-test target is sent to a native search. A
checkpoint holds up to 20 members of one ensemble, including partial progress.
Only the scheduler-warning signal requests a continuation; cancellation does
not requeue a job.
"""
from pathlib import Path
import argparse,concurrent.futures as cf,fcntl,gzip,hashlib,json,os,queue,shutil,signal,subprocess,sys,threading,time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
CODE=ROOT/'code'
STOP=threading.Event();REQUEUE=threading.Event();ACTIVE={};ACTIVE_LOCK=threading.RLock()
STORES={};STORE_LOCK=threading.RLock();ERRORS=[];COMPLETED=0
P=None;DATA={};UNITS={};RANK=None;JOBROOT=None;TOTAL=None;START_COMPLETED=0;NO_PROGRESS_ALLOCATIONS=0

def canonical(value):return json.dumps(value,sort_keys=True,allow_nan=False).encode()
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp.'+str(os.getpid()))
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temporary.replace(path)

def owner(dataset,level,split,shards):return (split+7*level+3*(dataset=='D2'))%shards

def load_protocol():
    p=json.loads((CODE/'PROTOCOL.json').read_text())
    unsigned={k:v for k,v in p.items() if k!='scientific_protocol_sha256'}
    assert hashlib.sha256(canonical(unsigned)).hexdigest()==p['scientific_protocol_sha256']
    assert p['SFS'] is False and p['KRR_refitting'] is False and p['fixed70_30_used'] is False
    assert p['outer_seed']==42 and p['outer_splits']==150 and p['members']==20
    for name,digest in p['code_source_sha256'].items():assert sha(CODE/name)==digest,name
    data={}
    for dataset,record in p['inputs'].items():
        source=ROOT/record['file'];assert sha(source)==record['sha256']
        with np.load(source,allow_pickle=False) as archive:
            a={k:archive[k].copy() for k in archive.files}
        ids=a['compound_ids'].tolist();names=a['feature_names'].tolist()
        assert len(ids)==len(set(ids))==(82 if dataset=='D1' else 78)
        assert a['X'].shape==(len(ids),120) and len(names)==120 and len(set(names))==120
        assert a['fit'].shape==(150,20,65 if dataset=='D1' else 63)
        assert a['validation'].shape==(150,20,8 if dataset=='D1' else 7)
        assert a['outer_test'].shape==(150,9 if dataset=='D1' else 8)
        assert np.isfinite(a['X']).all() and np.isfinite(a['y']).all()
        for split in range(150):
            outer=set(a['outer_train'][split]);test=set(a['outer_test'][split])
            assert outer.isdisjoint(test) and outer|test==set(range(len(ids)))
            for member in range(20):
                fit=set(a['fit'][split,member]);val=set(a['validation'][split,member])
                assert fit.isdisjoint(val) and fit|val==outer
        a['ids']=ids;a['names']=names
        for key in ['X','y','fit','validation','outer_test','outer_train']:a[key].flags.writeable=False
        data[dataset]=a
    return p,data

def make_input(dataset,level,split,member,p=None,data=None,units=None):
    p=P if p is None else p;data=DATA if data is None else data
    a=data[dataset];names=p['inputs'][dataset]['levels'][str(level)]
    assert len(names)==24+12*level
    columns=[a['names'].index(name) for name in names]
    fit=a['fit'][split,member];val=a['validation'][split,member]
    assert set(fit).isdisjoint(val) and not (set(fit)|set(val))&set(a['outer_test'][split])
    # The metadata comes from the fixed full-pool pilot; no selected-feature list.
    mapping=[]
    units=UNITS if units is None else units
    for i,name in enumerate(names):mapping.append(dict(units[name],feature=name,sisso_name='f'+str(i)))
    inp=dict(dataset=dataset,level=level,split=split,member=member,features=names,mapping=mapping,
        scientific_protocol_sha256=p['scientific_protocol_sha256'],native_binary_sha256=p['native_binary_sha256'],
        native_CPU_library_sha256=p['native_CPU_library_sha256'],fit_compounds=[a['ids'][i] for i in fit],
        validation_compounds=[a['ids'][i] for i in val],fit_targets=a['y'][fit].tolist(),validation_targets=a['y'][val].tolist(),
        compound_ids=a['ids'],query_descriptors=a['X'][:,columns].tolist(),input_scope='full_primary_pool')
    inp['input_signature']=hashlib.sha256(canonical(inp)).hexdigest()
    return inp

def validate_result(result,inp):
    for key in ['dataset','level','split','member','scientific_protocol_sha256','input_signature']:assert result[key]==inp[key],key
    assert result['outer_test_targets_loaded'] is False and result['fixed70_30_used'] is False
    assert result['supplied_native_validation_rows']==0 and result['supplied_native_outer_test_rows']==0
    assert result['supplied_native_fitting_rows']==len(inp['fit_compounds'])
    for dim in ['2','3']:
        outcome=result['dimensions'][dim];assert outcome['passed'],(dim,outcome)
        model=outcome['model']
        assert model['dimension']==int(dim) and model['features']==inp['features']
        assert model['fit_compounds']==inp['fit_compounds'] and model['validation_compounds']==inp['validation_compounds']
        assert model['mapping']==inp['mapping'] and model['input_signature']==inp['input_signature']
        assert sha_text(outcome['native_model_text'])==model['source_native_model_sha256']
        prediction=np.asarray(outcome['prediction']);score=np.asarray(outcome['score'])
        assert prediction.shape==score.shape==(len(inp['compound_ids']),)
        assert np.isfinite(prediction).all() and np.isfinite(score).all() and (score>=1).all()
        scale=outcome['calibration']['calibration_scale'];assert np.isfinite(scale) and scale>0

def sha_text(text):return hashlib.sha256(text.encode()).hexdigest()
def key_for(dataset,level,split):return f'{dataset}_L{level:02d}_s{split:03d}'
def checkpoint_path(key):return ROOT/'ensemble_checkpoints'/(key+'.json.gz')

def get_store(dataset,level,split):
    key=key_for(dataset,level,split)
    with STORE_LOCK:
        if key not in STORES:
            path=checkpoint_path(key)
            if path.exists():
                with gzip.open(path,'rt') as stream:value=json.load(stream)
                assert value['protocol_sha256']==P['scientific_protocol_sha256']
                assert (value['dataset'],value['level'],value['split'])==(dataset,level,split)
            else:value=dict(protocol_sha256=P['scientific_protocol_sha256'],dataset=dataset,level=level,split=split,members={})
            STORES[key]=[threading.Lock(),value]
        return STORES[key]

def save_member(task,result):
    global COMPLETED
    dataset,level,split,member=task;key=key_for(dataset,level,split)
    lock,value=get_store(dataset,level,split)
    with lock:
        assert str(member) not in value['members']
        value['members'][str(member)]=result
        value['complete']=len(value['members'])==20
        path=checkpoint_path(key);path.parent.mkdir(exist_ok=True)
        tmp=path.with_name(path.name+'.tmp.'+str(os.getpid()))
        with gzip.open(tmp,'wt',compresslevel=3) as stream:json.dump(value,stream,separators=(',',':'),allow_nan=False)
        tmp.replace(path)
        if value['complete']:
            with STORE_LOCK:STORES.pop(key,None)
    with ACTIVE_LOCK:COMPLETED+=1

def terminate_children():
    with ACTIVE_LOCK:processes=list(ACTIVE.values())
    for process in processes:
        if process.poll() is None:
            try:os.killpg(process.pid,signal.SIGTERM)
            except ProcessLookupError:pass

def preserve_failure(name,folder):
    dest=ROOT/'failures'/name;dest.mkdir(parents=True,exist_ok=True)
    for filename in ['INPUT.json','RESULT.json','native.log']:
        source=folder/filename
        if source.exists():shutil.copy2(source,dest/filename)

def cancel(sig,frame):
    if sig==signal.SIGUSR1:REQUEUE.set()
    else:REQUEUE.clear()
    STOP.set();terminate_children()

def run_native(task,cores):
    if STOP.is_set():return False
    dataset,level,split,member=task
    name=key_for(dataset,level,split)+f'_m{member:02d}'
    inp=make_input(*task);folder=JOBROOT/name;folder.mkdir(parents=True,exist_ok=True)
    atomic_json(folder/'INPUT.json',inp)
    env=os.environ.copy()
    for key in list(env):
        if key.startswith(('PMI_','PMIX_','OMPI_COMM_WORLD_')):env.pop(key,None)
    env.update(OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
        PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1')
    env.pop('PYTHONPATH',None)
    command=['taskset','-c',','.join(map(str,cores)),str(ROOT/'runtime/sisso126_cpu/bin/python'),'-u',str(CODE/'native_sisso.py'),
             '--input',str(folder/'INPUT.json'),'--output',str(folder/'RESULT.json')]
    with (folder/'native.log').open('w') as log:
        process=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        with ACTIVE_LOCK:ACTIVE[name]=process
        # A signal between Popen and registration cannot leave an orphaned fit.
        if STOP.is_set():terminate_children()
        while process.poll() is None:
            if STOP.wait(1):
                terminate_children()
                try:process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid,signal.SIGKILL);process.wait()
        with ACTIVE_LOCK:ACTIVE.pop(name,None)
    if process.returncode:
        if STOP.is_set():return False
        preserve_failure(name,folder)
        raise RuntimeError(name+' native exit '+str(process.returncode)+' '+(folder/'native.log').read_text()[-4000:])
    result=json.loads((folder/'RESULT.json').read_text())
    try:validate_result(result,inp)
    except BaseException:
        preserve_failure(name,folder)
        raise
    save_member(task,result);shutil.rmtree(folder)
    return True

def worker_loop(tasks,cores):
    while not STOP.is_set():
        try:task=tasks.get_nowait()
        except queue.Empty:return
        try:run_native(task,cores)
        except BaseException as error:
            with ACTIVE_LOCK:ERRORS.append(repr(error))
            STOP.set();REQUEUE.clear();terminate_children()
            return
        finally:tasks.task_done()

def progress(state):
    with ACTIVE_LOCK:running=len(ACTIVE);done=COMPLETED;errors=list(ERRORS)
    atomic_json(ROOT/'progress'/f'rank_{RANK:02d}.json',dict(state=state,rank=RANK,job_id=os.environ.get('SLURM_JOB_ID'),
        host=os.uname().nodename,protocol_sha256=P['scientific_protocol_sha256'],completed_members=done,
        assigned_members=TOTAL,active_native_processes=running,errors=errors,CPU_only=True,
        starting_completed_members=START_COMPLETED,completed_in_this_allocation=done-START_COMPLETED,
        allocations_without_progress=NO_PROGRESS_ALLOCATIONS,
        user_cancelled=STOP.is_set() and not REQUEUE.is_set() and not errors,
        scheduler_continuation=REQUEUE.is_set(),UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))

def main():
    global P,DATA,UNITS,RANK,JOBROOT,TOTAL,COMPLETED,START_COMPLETED,NO_PROGRESS_ALLOCATIONS
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rank',type=int,required=True);parser.add_argument('--shards',type=int,default=10)
    args=parser.parse_args();RANK=args.rank;assert args.shards==10 and RANK in range(10)
    P,DATA=load_protocol()
    execution=json.loads((CODE/'EXECUTION_MANIFEST.json').read_text())
    assert sha(CODE/'EXECUTION_MANIFEST.json')==os.environ['OCTET_EXECUTION_SHA256']
    assert execution['scientific_protocol_sha256']==P['scientific_protocol_sha256']
    for name,digest in execution['code_sha256'].items():assert sha(CODE/name)==digest,name
    assert sha(ROOT/'inputs/FEATURE_UNITS.json')==execution['feature_units_sha256']
    UNITS=json.loads((ROOT/'inputs/FEATURE_UNITS.json').read_text())
    # Feature units are frozen in the separately pinned execution manifest.
    gate=json.loads((ROOT/'pilot_results/PILOT_PASSED.json').read_text());assert gate['passed']
    assert gate['protocol_sha256']==P['scientific_protocol_sha256']
    assert all(v['original_reproduced'] for v in gate['records'] if v['scope'].startswith('restricted'))
    for sig in [signal.SIGTERM,signal.SIGINT,signal.SIGUSR1]:signal.signal(sig,cancel)
    (ROOT/'locks').mkdir(exist_ok=True)
    with (ROOT/'locks'/f'rank_{RANK:02d}.lock').open('a+') as ranklock:
        fcntl.flock(ranklock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        tasks=queue.Queue();TOTAL=0;completed=0
        # Equal numbers from each dataset and level in every shard.
        for split in range(150):
            for level in [8,0,7,1,6,2,5,3,4]:
                for dataset in ['D1','D2']:
                    if owner(dataset,level,split,args.shards)!=RANK:continue
                    lock,value=get_store(dataset,level,split);TOTAL+=20
                    for member in range(20):
                        if str(member) in value['members']:
                            validate_result(value['members'][str(member)],make_input(dataset,level,split,member));completed+=1
                        else:tasks.put((dataset,level,split,member))
                    if len(value['members'])==20:
                        with STORE_LOCK:STORES.pop(key_for(dataset,level,split),None)
        assert TOTAL==5400;COMPLETED=completed;START_COMPLETED=completed
        previous=ROOT/'progress'/f'rank_{RANK:02d}.json'
        if previous.exists():NO_PROGRESS_ALLOCATIONS=json.loads(previous.read_text()).get('allocations_without_progress',0)
        cores=sorted(os.sched_getaffinity(0))
        memory_mb=int(os.environ.get('SLURM_MEM_PER_NODE','32000'))
        peak_mb=max(v['peak_rss_kib']/1024 for v in gate['records'] if v['scope']=='full_primary_pool')
        slots=min(len(cores)//4,max(0,int((memory_mb-4096)/(2*peak_mb+256))))
        assert slots>=1,('Insufficient memory for the full-input pilot peak',memory_mb,peak_mb)
        slots=min(slots,max(1,tasks.qsize()))
        scratch_parent=Path(os.environ.get('TMPDIR','/tmp'))
        JOBROOT=scratch_parent/f'octet_sisso_full_{os.environ.get("SLURM_JOB_ID",os.getpid())}_{RANK:02d}'
        JOBROOT.mkdir(parents=True,exist_ok=True)
        progress('running')
        print(json.dumps(dict(rank=RANK,assigned_members=TOTAL,resumed_members=completed,pending_members=tasks.qsize(),
            CPU_slots=slots,CPUs_per_native=4,pilot_peak_MiB=peak_mb,memory_MiB=memory_mb)),flush=True)
        with cf.ThreadPoolExecutor(max_workers=slots) as pool:
            futures=[pool.submit(worker_loop,tasks,cores[4*i:4*i+4]) for i in range(slots)]
            while not all(f.done() for f in futures):
                time.sleep(1)
                if int(time.monotonic())%30==0:progress('checkpointing' if STOP.is_set() else 'running')
            for future in futures:future.result()
        assert not ACTIVE,'Native subprocesses remain alive'
        if not ERRORS:shutil.rmtree(JOBROOT)
        if ERRORS:
            progress('failed');raise RuntimeError('; '.join(ERRORS))
        if STOP.is_set():
            if REQUEUE.is_set():
                NO_PROGRESS_ALLOCATIONS=NO_PROGRESS_ALLOCATIONS+1 if COMPLETED==START_COMPLETED else 0
                if NO_PROGRESS_ALLOCATIONS>=2:
                    progress('allocation_too_short_for_native_search')
                    raise RuntimeError('No member completed in two allocations; a longer site allocation is needed, not another automatic retry')
            progress('scheduler_checkpointed' if REQUEUE.is_set() else 'cancelled')
            sys.exit(75 if REQUEUE.is_set() else 143)
        assert COMPLETED==TOTAL and tasks.empty(),(COMPLETED,TOTAL,tasks.qsize())
        progress('complete');print('Rank complete; all native processes exited',flush=True)

if __name__=='__main__':main()
