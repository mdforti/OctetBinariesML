"""Run the frozen orbital KRR fitting inside a small number of CPU allocations.

Each SLURM task is a node parent with a single-threaded process pool. A stable
hash assigns an ensemble to one global node rank. Only missing members from a
locked snapshot are fitted. Completed members are saved atomically after every
result, in one compressed JSON package per ensemble, without pickle/joblib.
"""
from __future__ import annotations
import argparse
import concurrent.futures as cf
import fcntl
import gzip
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import signal
import sys
import time

sys.dont_write_bytecode=True
import run_orbital as run


def plain(value):
    if isinstance(value,run.np.ndarray):return value.tolist()
    if isinstance(value,run.np.generic):return value.item()
    if isinstance(value,dict):return {str(k):plain(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [plain(v) for v in value]
    return value


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def identity(dataset,variant,level,split):
    return dict(dataset=dataset,variant=variant,level=int(level),split=int(split))


def package_path(output,ident):
    return Path(output)/'members'/f"{ident['dataset']}_{ident['variant']}_r{ident['level']:02d}_s{ident['split']:03d}.json.gz"


def load_package(path,p,ident=None):
    value=json.loads(gzip.decompress(Path(path).read_bytes()))
    expected=value.pop('payload_sha256')
    assert hashlib.sha256(canonical(value)).hexdigest()==expected,'Result checksum mismatch'
    assert value['format']=='octet_orbital_members_v1'
    assert value['scientific_protocol_sha256']==p['protocol_sha256']
    if ident is not None:assert value['ensemble']==ident
    assert set(value['members']) <= {str(i) for i in range(20)}
    return value


def save_package(path,value):
    value=plain(value)
    value['payload_sha256']=hashlib.sha256(canonical(value)).hexdigest()
    raw=gzip.compress(canonical(value),compresslevel=4,mtime=0)
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+f'.tmp.{os.getpid()}')
    temporary.write_bytes(raw)
    temporary.replace(path)


def owner(ident,world):
    return int(hashlib.sha256(canonical(ident)).hexdigest()[:16],16)%world


def process_dataset(dataset,records,args,p,rank,world):
    output=args.output
    (output/'members').mkdir(parents=True,exist_ok=True)
    (output/'progress').mkdir(parents=True,exist_ok=True)
    (output/'locks').mkdir(parents=True,exist_ok=True)
    prefix='gate' if args.gate else 'production'
    lock_path=output/'locks'/f'{prefix}_{dataset}_rank{rank:02d}_of{world:02d}.lock'
    with lock_path.open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assigned=[r for r in records if r['dataset']==dataset and owner(identity(dataset,r['variant'],r['level'],r['split']),world)==rank]
        # Ordering uses predefined feature counts, never a target or test score.
        assigned.sort(key=lambda r: (-(24+(24 if r['variant']=='sp' else 12)*r['level'])**2,r['split'],r['variant']))
        indexed={(r['variant'],r['level'],r['split']):r for r in assigned}
        cache={};completed=0;fresh=0;failures=0;stopping=[False]
        total=sum(len(r['missing_members']) for r in assigned)
        started=time.monotonic();last_report=0
        def stop(*unused):stopping[0]=True
        for signum in (signal.SIGTERM,signal.SIGINT):signal.signal(signum,stop)
        def get_package(key):
            if key not in cache:
                ident=identity(dataset,*key)
                path=package_path(output,ident)
                if path.exists():value=load_package(path,p,ident)
                else:value=dict(format='octet_orbital_members_v1',scientific_protocol_sha256=p['protocol_sha256'],
                    ensemble=ident,members={},source_worker_sha256=run.core.sha256(Path(__file__)))
                cache[key]=value
            return cache[key]
        def tasks():
            nonlocal completed
            for record in assigned:
                key=(record['variant'],record['level'],record['split'])
                value=get_package(key)
                expected=set(record['missing_members'])
                assert expected <= set(range(20))
                for member in sorted(expected):
                    if str(member) in value['members']:completed+=1
                    else:yield (*key,member)
                if expected <= {int(j) for j in value['members']}:cache.pop(key,None)
        iterator=iter(tasks())
        def report(state):
            nonlocal last_report
            record=dict(dataset=dataset,rank=rank,world=world,host=os.uname().nodename,pid=os.getpid(),
                job_id=os.environ.get('SLURM_JOB_ID'),UTC=run.now(),state=state,workers=args.workers,
                assigned_ensembles=len(assigned),requested_members=total,
                completed_requested_members=completed,fitted_this_session=fresh,failures=failures,
                scientific_protocol_sha256=p['protocol_sha256'],elapsed_seconds=time.monotonic()-started)
            run.write(output/'progress'/f'{prefix}_{dataset}_rank{rank:02d}_of{world:02d}.json',record)
            print(json.dumps(record),flush=True);last_report=time.monotonic()
        report('starting')
        with cf.ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn'),
                initializer=run.initialize_worker,initargs=(dataset,p)) as pool:
            pending={}
            def fill():
                while not stopping[0] and len(pending)<2*args.workers:
                    try:task=next(iterator)
                    except StopIteration:break
                    pending[pool.submit(run.task_worker,task)]=task
            fill()
            while pending:
                done,_=cf.wait(pending,timeout=30,return_when=cf.FIRST_COMPLETED)
                for future in done:
                    task=pending.pop(future)
                    try:
                        returned,result=future.result();assert returned==task
                        key=task[:3];member=task[3];value=get_package(key)
                        assert str(member) not in value['members']
                        result=plain(result)
                        result['cluster_origin']=dict(job_id=os.environ.get('SLURM_JOB_ID'),
                            host=os.uname().nodename,rank=rank,world=world,UTC=run.now())
                        value['members'][str(member)]=result
                        path=package_path(output,value['ensemble']);save_package(path,value)
                        # Check the actual on-disk encoding after each checkpoint.
                        restored=load_package(path,p,value['ensemble'])
                        assert restored['members'][str(member)]==result
                        completed+=1;fresh+=1
                        expected=set(indexed[key]['missing_members'])
                        if expected <= {int(j) for j in value['members']}:cache.pop(key,None)
                    except Exception:
                        failures+=1;stopping[0]=True
                        print('FIT_OR_CHECKPOINT_FAILURE',task,run.traceback.format_exc(),flush=True)
                if time.monotonic()-last_report>=30:report('draining' if stopping[0] else 'running')
                fill()
        assert failures==0,'At least one task failed; saved checkpoints are retained'
        assert completed==total,'Allocation stopped before all requested members completed; resume from saved packages'
        report('complete')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tasks',type=Path,required=True)
    parser.add_argument('--ready',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--dataset',choices=['D1','D2'])
    parser.add_argument('--job-shard',type=int,default=0)
    parser.add_argument('--job-shards',type=int,default=5)
    parser.add_argument('--workers',type=int,default=int(os.environ.get('SLURM_CPUS_PER_TASK','1')))
    parser.add_argument('--gate',action='store_true')
    args=parser.parse_args()
    assert os.environ.get('SLURM_JOB_ID'),'Run fitting only inside an allocation'
    assert 1<=args.workers<=int(os.environ.get('SLURM_CPUS_PER_TASK',args.workers))
    assert len(os.sched_getaffinity(0))>=args.workers
    p=run.protocol()
    if args.ready:
        print('WAITING_FOR_CHECKPOINT_HANDOFF',str(args.ready),flush=True)
        while not args.ready.exists():time.sleep(5)
        ready=run.read(args.ready)
        assert ready['scientific_protocol_sha256']==p['protocol_sha256']
        assert ready['job_shards_per_dataset']==args.job_shards
        assert run.core.sha256(args.tasks)==ready['tasks_sha256']
    task_map=run.read(args.tasks)
    assert task_map['scientific_protocol_sha256']==p['protocol_sha256']
    assert task_map['source_worker_sha256']==run.core.sha256(Path(__file__))
    assert all(len(r['missing_members'])==len(set(r['missing_members'])) for r in task_map['records'])
    ntasks=int(os.environ.get('SLURM_NTASKS','1'));node_rank=int(os.environ.get('SLURM_PROCID','0'))
    if args.gate:
        assert ntasks==1
        for dataset in ('D1','D2'):process_dataset(dataset,task_map['records'],args,p,0,1)
    else:
        assert args.dataset and ntasks==2 and 0<=args.job_shard<args.job_shards
        rank=args.job_shard*ntasks+node_rank;world=args.job_shards*ntasks
        process_dataset(args.dataset,task_map['records'],args,p,rank,world)


if __name__=='__main__':main()
