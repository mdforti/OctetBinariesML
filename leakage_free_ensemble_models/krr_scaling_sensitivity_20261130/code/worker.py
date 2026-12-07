"""Finite one-core-per-member KRR work; save every completed fit and exit cleanly."""
from pathlib import Path
import argparse,concurrent.futures as cf,fcntl,gzip,json,os,queue,shutil,signal,subprocess,sys,threading,time
import numpy as np
import common as c
import infrastructure
ROOT=c.ROOT;STOP=threading.Event();CONTINUE=threading.Event();ACTIVE={};ACTIVE_LOCK=threading.RLock()
STORES={};STORE_LOCK=threading.RLock();ERRORS=[];P=None;D=None;RANK=None;JOBROOT=None;DONE=0;START=0;TOTAL=6000;NO_PROGRESS=0

def key(level,split):return 'L%02d_s%03d'%(level,split)
def path_for(level,split):return ROOT/'checkpoints'/(key(level,split)+'.json.gz')
def store(level,split):
    k=key(level,split)
    with STORE_LOCK:
        if k not in STORES:
            path=path_for(level,split)
            if path.exists():
                with gzip.open(path,'rt') as stream:value=json.load(stream)
                assert value['scientific_protocol_sha256']==P['scientific_protocol_sha256'] and value['level']==level and value['split']==split
            else:value=dict(scientific_protocol_sha256=P['scientific_protocol_sha256'],level=level,split=split,members={},complete=False)
            STORES[k]=(threading.Lock(),value)
        return STORES[k]
def save(task,value):
    global DONE
    level,split,member=task;lock,record=store(level,split)
    with lock:
        assert str(member) not in record['members'];record['members'][str(member)]=value;record['complete']=len(record['members'])==20
        path=path_for(level,split);path.parent.mkdir(exist_ok=True);temp=path.with_name(path.name+'.tmp.'+str(os.getpid()))
        with gzip.open(temp,'wt',compresslevel=3) as stream:json.dump(record,stream,separators=(',',':'),allow_nan=False)
        temp.replace(path)
        if record['complete']:
            with STORE_LOCK:STORES.pop(key(level,split),None)
    with ACTIVE_LOCK:DONE+=1

def seed_gate(gate):
    seeded=[]
    for rec in gate['records']:
        task=tuple(rec['task']);level,split,member=task
        if split%1!=RANK:continue
        source=ROOT/rec['scaled_fit_file'];assert c.sha(source)==rec['scaled_fit_sha256']
        with gzip.open(source,'rt') as f:value=json.load(f)
        inp=c.make_input(P,D,*task);c.validate_result(value,inp);lock,old=store(level,split)
        if str(member) in old['members']:assert c.canonical(old['members'][str(member)])==c.canonical(value)
        else:save(task,value)
        seeded.append(list(task))
    c.atomic_json(ROOT/'plan'/('GATE_MEMBERS_SEEDED_rank%02d.json'%RANK),dict(tasks=seeded,raw_reference_members_reused=False))

def terminate():
    with ACTIVE_LOCK:children=list(ACTIVE.values())
    for child in children:
        if child.poll() is None:
            try:os.killpg(child.pid,signal.SIGTERM)
            except ProcessLookupError:pass

def signal_stop(sig,frame):
    if sig==signal.SIGUSR1:CONTINUE.set()
    else:CONTINUE.clear()
    STOP.set();terminate()

def run_one(task,core):
    if STOP.is_set():return
    level,split,member=task;name=key(level,split)+'_m%02d'%member;folder=JOBROOT/name;folder.mkdir(parents=True)
    inp=c.make_input(P,D,*task);c.atomic_json(folder/'INPUT.json',inp)
    env=os.environ.copy()
    for namekey in list(env):
        if namekey.startswith(('PMI_','PMIX_','OMPI_COMM_WORLD_')):env.pop(namekey,None)
    env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',MPLCONFIGDIR=str(JOBROOT/'mpl'))
    env.pop('PYTHONPATH',None)
    cmd=['taskset','-c',str(core),str(ROOT/'runtime/common33/bin/python'),'-u',str(ROOT/'code/fit_member.py'),'--input',str(folder/'INPUT.json'),'--output',str(folder/'RESULT.json')]
    with (folder/'native.log').open('w') as out:
        child=subprocess.Popen(cmd,env=env,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
        with ACTIVE_LOCK:ACTIVE[name]=child
        if STOP.is_set():terminate()
        while child.poll() is None:
            if STOP.wait(1):
                terminate()
                try:child.wait(timeout=15)
                except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
        with ACTIVE_LOCK:ACTIVE.pop(name,None)
    if child.returncode:
        if STOP.is_set():return
        failed=ROOT/'failures'/name;failed.parent.mkdir(exist_ok=True);shutil.copytree(folder,failed,dirs_exist_ok=True)
        raise RuntimeError(name+' exit '+str(child.returncode)+' '+(folder/'native.log').read_text()[-3500:])
    value=json.loads((folder/'RESULT.json').read_text())
    try:c.validate_result(value,inp)
    except BaseException:
        failed=ROOT/'failures'/name;failed.parent.mkdir(exist_ok=True);shutil.copytree(folder,failed,dirs_exist_ok=True);raise
    save(task,value);shutil.rmtree(folder)

def loop(tasks,core):
    while not STOP.is_set():
        try:task=tasks.get_nowait()
        except queue.Empty:return
        try:run_one(task,core)
        except BaseException as error:
            with ACTIVE_LOCK:ERRORS.append(repr(error))
            CONTINUE.clear();STOP.set();terminate();return
        finally:tasks.task_done()

def progress(state):
    with ACTIVE_LOCK:active=len(ACTIVE);done=DONE;errors=list(ERRORS)
    c.atomic_json(ROOT/'progress'/('rank_%02d.json'%RANK),dict(state=state,rank=RANK,job_id=os.environ.get('SLURM_JOB_ID'),host=os.uname().nodename,
        completed_members=done,assigned_members=TOTAL,active_native_processes=active,errors=errors,starting_completed_members=START,
        completed_in_this_allocation=done-START,allocations_without_progress=NO_PROGRESS,
        user_cancelled=STOP.is_set() and not CONTINUE.is_set() and not errors,UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))

def main():
    global P,D,RANK,JOBROOT,DONE,START,NO_PROGRESS
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--rank',type=int,required=True);a=parser.parse_args();RANK=a.rank;assert RANK==0
    P=infrastructure.verify();D=c.load_data(P);gate=json.loads((ROOT/'gate/GATE_PASSED.json').read_text())
    assert gate['passed'] and gate['scientific_protocol_sha256']==P['scientific_protocol_sha256']
    for name,digest in gate['source_sha256'].items():assert c.sha(ROOT/'code'/name)==digest,name
    for sig in [signal.SIGUSR1,signal.SIGTERM,signal.SIGINT]:signal.signal(sig,signal_stop)
    (ROOT/'locks').mkdir(exist_ok=True)
    with (ROOT/'locks'/('rank_%02d.lock'%RANK)).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);seed_gate(gate);tasks=queue.Queue();completed=0;total=0
        for split in range(150):
            if split%1!=RANK:continue
            for level in [4,0]:
                _,old=store(level,split);total+=20
                for member in range(20):
                    if str(member) in old['members']:
                        c.validate_result(old['members'][str(member)],c.make_input(P,D,level,split,member));completed+=1
                    else:tasks.put((level,split,member))
                if old['complete']:
                    with STORE_LOCK:STORES.pop(key(level,split),None)
        assert total==TOTAL;DONE=completed;START=completed
        previous=ROOT/'progress'/('rank_%02d.json'%RANK)
        if previous.exists():NO_PROGRESS=json.loads(previous.read_text()).get('allocations_without_progress',0)
        cores=sorted(os.sched_getaffinity(0));memory=int(os.environ.get('SLURM_MEM_PER_NODE','0'))
        if memory<=0:
            memory=int(next(v for v in Path('/proc/meminfo').read_text().splitlines() if v.startswith('MemTotal:')).split()[1])//1024
        peak=max(v['peak_rss_kib']/1024 for v in gate['records']);slots=min(len(cores),max(0,int((memory-4096)/(2*peak+256))))
        assert slots>=1;slots=min(slots,max(1,tasks.qsize()))
        JOBROOT=Path(os.environ.get('TMPDIR','/tmp'))/('octet_krr_scaling_%s_rank%d'%(os.environ.get('SLURM_JOB_ID',str(os.getpid())),RANK));JOBROOT.mkdir(parents=True,exist_ok=True)
        progress('running');print(json.dumps(dict(rank=RANK,total=TOTAL,resumed=completed,pending=tasks.qsize(),CPU_slots=slots,pilot_peak_MiB=peak)),flush=True)
        with cf.ThreadPoolExecutor(max_workers=slots) as pool:
            futures=[pool.submit(loop,tasks,cores[i]) for i in range(slots)];last=0
            while not all(f.done() for f in futures):
                time.sleep(1)
                if time.monotonic()-last>30:progress('checkpointing' if STOP.is_set() else 'running');last=time.monotonic()
            for future in futures:future.result()
        assert not ACTIVE,'Native fitting processes still alive'
        if not ERRORS:shutil.rmtree(JOBROOT)
        if ERRORS:progress('failed');raise RuntimeError('; '.join(ERRORS))
        if STOP.is_set():
            if CONTINUE.is_set():
                NO_PROGRESS=NO_PROGRESS+1 if DONE==START else 0
                if NO_PROGRESS>=2:progress('allocation_too_short');raise RuntimeError('No fit completed in two allocations; do not keep retrying')
            progress('scheduler_checkpointed' if CONTINUE.is_set() else 'cancelled');sys.exit(75 if CONTINUE.is_set() else 143)
        assert DONE==TOTAL and tasks.empty();progress('complete');print('Rank complete; all fitting processes exited',flush=True)
if __name__=='__main__':main()
