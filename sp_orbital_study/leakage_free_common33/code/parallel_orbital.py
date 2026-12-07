"""Distribute the frozen orbital rerun without changing any member fitting.

Ancona/Marauder own all averaged packages and resolved Rec1..3. Dallas owns
resolved Rec4..8 for both datasets. Each HDF5 package has exactly one writer.
The original scientific code, source hashes, partitions, SFS, grid and weights
remain frozen; this module changes only CPU placement and progress accounting.
"""
from __future__ import annotations
import argparse
import concurrent.futures as cf
from contextlib import ExitStack
import fcntl
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

sys.dont_write_bytecode=True
import run_orbital as run

HERE=Path(__file__).resolve().parent
PLAN=HERE.parent/'PARALLEL_PLAN.json'
LOCAL=[('avg',level) for level in range(1,9)]+[('sp',level) for level in range(1,4)]
DALLAS=[('sp',level) for level in range(4,9)]


def prepare():
    p=run.protocol()
    assert set(LOCAL).isdisjoint(DALLAS)
    assert set(LOCAL)|set(DALLAS)=={(v,l) for v in ('avg','sp') for l in range(1,9)}
    plan=dict(created_UTC=run.now(),scientific_protocol_sha256=p['protocol_sha256'],
        scheduler_sha256=run.core.sha256(Path(__file__)),
        roles={'D1_local':dict(host='ancona',workers=18,packages=LOCAL),
               'D2_local':dict(host='marauder',workers=14,packages=LOCAL),
               'D1_dallas':dict(host='dallas',workers=32,packages=DALLAS),
               'D2_dallas':dict(host='dallas',workers=32,packages=DALLAS)},
        scientific_fitting_changed=False,one_writer_per_package=True,
        shared_storage=str(run.OUT),all_original150_splits_and20_members=True)
    plan['plan_sha256']=hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()
    assert not PLAN.exists()
    run.write(PLAN,plan)
    print('Parallel plan prepared:',plan['plan_sha256'],flush=True)


def plan():
    p=run.read(PLAN)
    assert p['scheduler_sha256']==run.core.sha256(Path(__file__))
    unsigned={k:v for k,v in p.items() if k!='plan_sha256'}
    assert p['plan_sha256']==hashlib.sha256(json.dumps(unsigned,sort_keys=True).encode()).hexdigest()
    assert p['scientific_protocol_sha256']==run.protocol()['protocol_sha256']
    return p


def matching(path,p):
    if path.exists():
        status=run.read(path)
        if status.get('plan_sha256')==p['plan_sha256']:
            return status
    return None


def counts(handles):
    return (sum(int(h['complete'][:].sum()) for h in handles.values()),
        {f'{v}_Rec{l}':int(h['ensemble_complete'][:].sum()) for (v,l),h in handles.items()})


def work(dataset,role):
    p=plan();scientific=run.protocol()
    spec=p['roles'][dataset+'_'+role]
    host=os.uname().nodename.split('.')[0]
    assert host==spec['host']
    workers=spec['workers'];packages=[tuple(x) for x in spec['packages']]
    root=run.OUT/dataset;root.mkdir(parents=True,exist_ok=True)
    progress=root/f'PARALLEL_{role.upper()}_STATUS.json'
    ready=root/'PARALLEL_READY.json'
    began=time.monotonic();stopping=[False];failures=0
    def stop(*unused):
        stopping[0]=True
        if role=='local' and ready.exists():
            state=run.read(ready);state['stopping']=True;run.write(ready,state)
    for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,stop)
    with ExitStack() as resources:
        own_lock=resources.enter_context((root/f'parallel_{role}.lock').open('a+'))
        fcntl.flock(own_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if role=='local':
            # The legacy parent drains and closes every HDF5 file before it
            # releases this lock. Keep the same lock until BOTH shards close,
            # which also gates the automatic completed-result analysis.
            coordinator=resources.enter_context((root/'coordinator.lock').open('a+'))
            print(run.now(),dataset,role,'waiting for legacy coordinator to close safely',flush=True)
            fcntl.flock(coordinator,fcntl.LOCK_EX)
            if stopping[0]:return
            old_remote=matching(root/'PARALLEL_DALLAS_STATUS.json',p)
            remote_base=old_remote
            if remote_base is None:
                completed=0;ensembles={}
                for v,l in DALLAS:
                    with run.h5py.File(run.package_path(dataset,v,l),'r') as h:
                        assert h.attrs['protocol_sha256']==scientific['protocol_sha256']
                        completed+=int(h['complete'][:].sum())
                        ensembles[f'{v}_Rec{l}']=int(h['ensemble_complete'][:].sum())
                remote_base=dict(completed_members=completed,completed_ensembles=ensembles,
                    failures_this_run=0,handles_closed=False,state='waiting',workers=32)
        else:
            print(run.now(),dataset,role,'waiting for the legacy-writer handoff',flush=True)
            while matching(ready,p) is None:
                if stopping[0]:return
                time.sleep(5)
            if run.read(ready).get('stopping'):return
            remote_base=None
        handles={};member_count=0;ensemble_counts={};own_status={}
        def own_state(state,closed=False):
            return dict(dataset=dataset,role=role,host=host,pid=os.getpid(),UTC=run.now(),
                plan_sha256=p['plan_sha256'],protocol_sha256=scientific['protocol_sha256'],
                workers=workers,completed_members=member_count,total_members=len(packages)*3000,
                completed_ensembles=ensemble_counts,failures_this_run=failures,
                handles_closed=closed,state=state,elapsed_seconds=time.monotonic()-began)
        def global_state(local):
            remote=matching(root/'PARALLEL_DALLAS_STATUS.json',p) or remote_base
            members=local['completed_members']+remote['completed_members']
            both_closed=local['handles_closed'] and remote['handles_closed']
            all_complete=(members==48000 and both_closed and local['state']=='complete' and remote['state']=='complete')
            state=dict(dataset=dataset,host=host,pid=os.getpid(),UTC=run.now(),
                completed_members=members,total_members=48000,
                failures_this_run=local['failures_this_run']+remote['failures_this_run'],
                workers=workers+32,elapsed_seconds=time.monotonic()-began,
                stopping=stopping[0] or local['state']=='stopped' or remote['state']=='stopped',
                completed_ensembles={**local['completed_ensembles'],**remote['completed_ensembles']},
                shards={host:local,'dallas':remote},all_packages_closed=both_closed,
                state='complete' if all_complete else 'running',plan_sha256=p['plan_sha256'])
            # Keep the actual count while closing; the explicit complete/closed
            # state and held coordinator lock both gate completed-result analysis.
            if members==48000 and not all_complete:state['state']='closing_packages'
            run.write(root/'STATUS.json',state)
            return all_complete
        try:
            for v,l in sorted(packages):
                lock=resources.enter_context((root/f'package_{v}_{l:02d}.lock').open('a+'))
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                path=run.package_path(dataset,v,l)
                run.create_package(path,dataset,v,l,scientific)
                handles[v,l]=run.h5py.File(path,'r+')
                for split in range(150):run.finish_ensemble(handles[v,l],split,scientific)
            member_count,ensemble_counts=counts(handles)
            own_status=own_state('fitting');run.write(progress,own_status)
            if role=='local':
                global_state(own_status)
                run.write(ready,dict(plan_sha256=p['plan_sha256'],UTC=run.now(),
                    local_host=host,local_pid=os.getpid(),legacy_writer_closed=True,stopping=False))
            tasks=[(v,l,s,j) for s in range(150) for v,l in packages for j in range(20)
                if not handles[v,l]['complete'][s,j]]
            print(run.now(),dataset,role,'START',workers,'workers;',member_count,'saved;',len(tasks),'remaining',flush=True)
            iterator=iter(tasks);last_report=0
            with cf.ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn'),
                    initializer=run.initialize_worker,initargs=(dataset,scientific)) as pool:
                pending={}
                def fill():
                    while not stopping[0] and len(pending)<2*workers:
                        try:task=next(iterator)
                        except StopIteration:break
                        pending[pool.submit(run.task_worker,task)]=task
                fill()
                while pending:
                    done,_=cf.wait(pending,timeout=20,return_when=cf.FIRST_COMPLETED)
                    for future in done:
                        task=pending.pop(future)
                        try:
                            returned,result=future.result();assert returned==task
                            run.store_result(handles[task[0],task[1]],task,result,scientific)
                            member_count+=1
                        except Exception:
                            failures+=1
                            print(run.now(),'FAILED',task,run.traceback.format_exc(),flush=True)
                            if failures>=3:stop()
                    if role=='dallas' and run.read(ready).get('stopping'):stopping[0]=True
                    if stopping[0] or time.monotonic()-last_report>=10:
                        _,ensemble_counts=counts(handles)
                        own_status=own_state('draining' if stopping[0] else 'fitting')
                        run.write(progress,own_status)
                        if role=='local':global_state(own_status)
                        print(run.now(),dataset,role,member_count,'/',len(packages)*3000,'members; failures',failures,flush=True)
                        last_report=time.monotonic()
                    fill()
            member_count,ensemble_counts=counts(handles)
        finally:
            for handle in handles.values():handle.close()
        final_state='complete' if member_count==len(packages)*3000 and failures==0 else 'stopped'
        own_status=own_state(final_state,closed=True);run.write(progress,own_status)
        print(run.now(),dataset,role,final_state,member_count,'closed all owned packages',flush=True)
        if role=='local':
            while True:
                if global_state(own_status):break
                remote=matching(root/'PARALLEL_DALLAS_STATUS.json',p) or remote_base
                if remote.get('state')=='stopped' and remote.get('handles_closed'):break
                if stopping[0]:
                    state=run.read(ready);state['stopping']=True;run.write(ready,state)
                    if remote.get('handles_closed'):break
                time.sleep(20)


def start(dataset,role):
    p=plan();spec=p['roles'][dataset+'_'+role]
    assert os.uname().nodename.split('.')[0]==spec['host']
    root=run.OUT/dataset;root.mkdir(parents=True,exist_ok=True)
    with (root/f'parallel_{role}.lock').open('a+') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    with (root/f'parallel_{role}.log').open('ab',buffering=0) as output:
        process=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'work','--dataset',dataset,'--role',role],
            stdin=subprocess.DEVNULL,stdout=output,stderr=subprocess.STDOUT,start_new_session=True)
    run.write(root/f'PARALLEL_{role.upper()}_LAUNCH.json',dict(pid=process.pid,host=spec['host'],
        workers=spec['workers'],UTC=run.now(),plan_sha256=p['plan_sha256']))
    print(dataset,role,'launched',process.pid,'with',spec['workers'],'workers',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','start','work'])
    parser.add_argument('--dataset',choices=['D1','D2'])
    parser.add_argument('--role',choices=['local','dallas'])
    a=parser.parse_args()
    if a.action=='prepare':prepare()
    else:
        assert a.dataset and a.role
        if a.action=='start':start(a.dataset,a.role)
        else:work(a.dataset,a.role)


if __name__=='__main__':main()
