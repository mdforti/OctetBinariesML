"""Keep ICAMS jobs running while queued; hand off saved work when CPUs start.

The controller owns the canonical HDF5 writers after migration. Elysium fits
only members missing from the frozen handoff snapshot and returns checksummed
JSON checkpoints. No feature selection, kernel setting or weighting is changed.
"""
from __future__ import annotations
import argparse
from contextlib import ExitStack
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time

sys.dont_write_bytecode=True
import run_orbital as run
import elysium_orbital_worker as worker

HERE=Path(__file__).resolve().parent
PLAN=HERE.parent/'ELYSIUM_PLAN.json'
ROOT=run.OUT/'elysium_transfer'
REMOTE_PROJECT='/home/kumarrn7/Projects/2025_octetbinaryiesml_orbital_cpu'
REMOTE_OUTPUT='/lustre/kumarrn7/octet_orbital_common33_20261110'


class RemoteTransportError(RuntimeError):
    """Connection failed; checkpoint contents and scientific errors are untouched."""


def ssh(host,command,timeout=120):
    if host==os.uname().nodename.split('.')[0]:
        args=['bash','-c',command]
    else:args=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15',
               '-o','ServerAliveInterval=30','-o','ServerAliveCountMax=3',host,command]
    try:
        result=subprocess.run(args,text=True,capture_output=True,timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise RemoteTransportError(f'SSH command on {host} timed out after {timeout}s') from exc
    if result.returncode:
        detail=result.stderr[-2500:]+result.stdout[-1000:]
        message=f'SSH command on {host} failed: '+detail
        connection_errors=('permission denied (','connection reset','connection timed out',
            'connection refused','connection closed','connection unexpectedly closed',
            'could not resolve hostname','no route to host','broken pipe')
        if result.returncode==255 or any(part in detail.lower() for part in connection_errors):
            raise RemoteTransportError(message)
        raise RuntimeError(message)
    return result.stdout


def remote(code,timeout=120):
    command=shlex.join(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','ServerAliveInterval=30','-o','ServerAliveCountMax=3','elysium',shlex.join(['python3','-c',code])])
    return ssh('marauder',command,timeout)


def upload(local,relative):
    ssh('marauder',shlex.join(['scp','-q',str(local),'elysium:'+REMOTE_PROJECT+'/'+relative]),120)


def pull():
    incoming=ROOT/'received';incoming.mkdir(parents=True,exist_ok=True)
    command=shlex.join(['rsync','-a','--no-owner','--no-group','--include=*.json.gz','--exclude=*',
        'elysium:'+REMOTE_OUTPUT+'/members/',str(incoming)+'/'])
    ssh('marauder',command,180)
    return incoming


def get_plan():
    p=run.read(PLAN)
    unsigned={k:v for k,v in p.items() if k!='plan_sha256'}
    assert p['plan_sha256']==hashlib.sha256(worker.canonical(unsigned)).hexdigest()
    assert p['scientific_protocol_sha256']==run.protocol()['protocol_sha256']
    assert p['source_worker_sha256']==run.core.sha256(HERE/'elysium_orbital_worker.py')
    assert p['source_controller_sha256']==run.core.sha256(Path(__file__))
    assert 1<=p['nodes_total']<=20 and p['production_jobs']==10 and p['cpus_total']==960
    return p


def job_states(p):
    initial=[str(item['job_id']) for item in p['jobs']]
    runtime=run.read(ROOT/'ACTIVE_JOB_IDS.json') if (ROOT/'ACTIVE_JOB_IDS.json').exists() else {}
    current={job:runtime.get(job,job) for job in initial}
    ids=list(current.values())
    assert len(ids)==10 and all(j.isdecimal() for j in ids)
    code=f'''import subprocess,json
ids={ids!r}
states={{}}
for command,mode in [(["squeue","--noheader","-j",",".join(ids),"-o","%i|%T|%S|%R"],"queue"),(["sacct","-X","-n","-P","-j",",".join(ids),"--format=JobIDRaw,State,ExitCode"],"accounting")]:
 r=subprocess.run(command,text=True,capture_output=True,timeout=30)
 if r.returncode and mode=="accounting":continue
 for line in r.stdout.splitlines():
  fields=line.split("|")
  if not fields or fields[0] not in ids:continue
  if mode=="queue":states[fields[0]]={{"state":fields[1],"start":fields[2],"reason":fields[3]}}
  elif fields[0] not in states:states[fields[0]]={{"state":fields[1].split()[0],"exit_code":fields[2]}}
print(json.dumps(states))
'''
    actual=json.loads(remote(code,100))
    return {initial_id:dict(actual[current_id],actual_job_id=current_id) for initial_id,current_id in current.items() if current_id in actual}


def requeue_interrupted(plan,states):
    if not plan.get('checkpointed_filler_jobs'):return states
    eligible=[job for job,value in states.items() if value['state'] in ('TIMEOUT','PREEMPTED','NODE_FAIL')
        or (value['state']=='FAILED' and value.get('exit_code','').startswith('75:'))]
    if not eligible:return states
    specs={str(j['job_id']):j for j in plan['jobs']}
    requests=[dict(initial_id=j,actual_id=states[j].get('actual_job_id',j),command=specs[j]['command']) for j in eligible]
    code=f'''import subprocess,json
requests={requests!r}
results=[]
for item in requests:
 r=subprocess.run(["scontrol","requeue",item["actual_id"]],text=True,capture_output=True)
 value=dict(initial_id=item["initial_id"],old_id=item["actual_id"],requeue_returncode=r.returncode,stderr=r.stderr)
 if r.returncode:
  check=subprocess.run(["squeue","--noheader","--user","kumarrn7","-o","%i|%T"],text=True,capture_output=True)
  assert check.returncode==0,"Could not verify that the old job has left the queue"
  active=any(line.split("|",1)[0]==item["actual_id"] for line in check.stdout.splitlines())
  value["already_active"]=active
  if not active:
   replacement=subprocess.run(item["command"],text=True,capture_output=True)
   value.update(submit_returncode=replacement.returncode,new_id=replacement.stdout.strip().split(";")[0],submit_stderr=replacement.stderr)
 results.append(value)
print(json.dumps(results))
'''
    results=json.loads(remote(code))
    runtime=run.read(ROOT/'ACTIVE_JOB_IDS.json') if (ROOT/'ACTIVE_JOB_IDS.json').exists() else {}
    with (ROOT/'REQUEUE_HISTORY.jsonl').open('a') as stream:
        for result in results:
            stream.write(json.dumps(dict(UTC=run.now(),previous_state=states[result['initial_id']]['state'],**result))+'\n')
            if result['requeue_returncode'] and not result.get('already_active'):
                assert result['submit_returncode']==0 and result['new_id'].isdecimal(),'Could not resume stopped job: '+result.get('submit_stderr','')
                runtime[result['initial_id']]=result['new_id']
    run.write(ROOT/'ACTIVE_JOB_IDS.json',runtime)
    return job_states(plan)


def controller_status(phase,**values):
    record=dict(phase=phase,UTC=run.now(),pid=os.getpid(),host=os.uname().nodename,**values)
    run.write(ROOT/'CONTROLLER_STATUS.json',record)
    print(json.dumps(record),flush=True)


def signal_host(host,targets,children=False):
    code=f'''import json,os,signal
from pathlib import Path
targets={targets!r}
changed=[]
for pid,marker in targets:
 path=Path(f"/proc/{{pid}}/cmdline")
 if not path.exists():continue
 args=path.read_bytes()
 if marker.encode() not in args:continue
 if not {children!r}:
  os.kill(pid,signal.SIGTERM);changed.append(pid)
 else:
  for proc in Path("/proc").iterdir():
   if not proc.name.isdigit():continue
   try:
    lines=(proc/"status").read_text().splitlines();ppid=next(int(x.split()[1]) for x in lines if x.startswith("PPid:"));cmd=(proc/"cmdline").read_bytes()
   except (FileNotFoundError,PermissionError,StopIteration,ProcessLookupError):continue
   if ppid==pid and b"multiprocessing.spawn" in cmd:
    try:os.kill(int(proc.name),signal.SIGTERM);changed.append(int(proc.name))
    except ProcessLookupError:pass
print(json.dumps(changed))
'''
    return json.loads(ssh(host,shlex.join(['/home/users/kumarrn7/.local/share/octet-krr-common33/bin/python','-c',code]),60))


def stop_current_servers(dataset):
    targets={'ancona':[],'marauder':[],'dallas':[]}
    host={'D1':'ancona','D2':'marauder'}[dataset]
    root=run.OUT/dataset
    for filename,marker in [('ANALYSIS_LAUNCH.json','analyze_orbitals.py'),('PARALLEL_LOCAL_LAUNCH.json','parallel_orbital.py')]:
        value=run.read(root/filename);targets[host].append((value['pid'],marker))
    value=run.read(root/'PARALLEL_DALLAS_LAUNCH.json');targets['dallas'].append((value['pid'],'parallel_orbital.py'))
    for host,items in targets.items():
        if items:print('DRAIN_REQUEST',dataset,host,signal_host(host,items),flush=True)
    # Bound the handoff delay: results already returned are saved by the
    # writer parents; unfinished searches are retried from the missing mask.
    time.sleep(20)
    for host,items in targets.items():
        if items:print('CANCEL_UNFINISHED_WORKERS',dataset,host,signal_host(host,items,children=True),flush=True)
    run.write(ROOT/f'SERVER_HANDOFF_{dataset}.json',dict(UTC=run.now(),targets=targets,
        completed_HDF5_members_retained=True,writer_parents_not_terminated=True,
        unfinished_searches_recomputed_from_snapshot=True))


def open_packages(resources,p,dataset):
    handles={}
    lock=resources.enter_context((run.OUT/dataset/'coordinator.lock').open('a+'))
    fcntl.flock(lock,fcntl.LOCK_EX)
    for variant in ('avg','sp'):
        for level in range(1,9):
            lock=resources.enter_context((run.OUT/dataset/f'package_{variant}_{level:02d}.lock').open('a+'))
            fcntl.flock(lock,fcntl.LOCK_EX)
            h=resources.enter_context(run.h5py.File(run.package_path(dataset,variant,level),'r+'))
            assert h.attrs['protocol_sha256']==p['protocol_sha256']
            if 'elysium_origin_json' not in h:h.create_dataset('elysium_origin_json',shape=(150,20),dtype=run.h5py.string_dtype())
            for split in range(150):run.finish_ensemble(h,split,p)
            handles[dataset,variant,level]=h
    return handles


def ingest(path,handles,p,cache):
    package=worker.load_package(path,p)
    ident=package['ensemble'];dataset=ident['dataset'];variant=ident['variant'];level=ident['level'];split=ident['split']
    key=(dataset,variant,level);h=handles[key]
    if key not in cache:cache[key]=run.data(*key)
    X,y=cache[key]
    part=p['partitions'][dataset][split];added=0
    for number,result in package['members'].items():
        j=int(number);record=part['members'][j]
        fi=run.np.asarray(result['fit_index'],dtype=int);vi=run.np.asarray(result['calibration_index'],dtype=int)
        assert X.index[fi].tolist()==record['fit_compounds']
        assert X.index[vi].tolist()==record['own_validation_compounds']
        assert result['training_data_sha256']==run.table_hash(X.iloc[fi],y.iloc[fi])
        chosen=run.np.asarray(result['selected'],dtype=int)
        assert len(chosen)>0 and chosen.tolist()==sorted(set(chosen.tolist())) and chosen.min()>=0 and chosen.max()<X.shape[1]
        cv=run.np.asarray(result['cv_mse'],dtype=float)
        assert cv.shape==(33,10) and run.np.isfinite(cv).all()
        assert int(cv.mean(axis=1).argmin())==result['candidate']
        prediction=run.np.asarray(result['prediction'],dtype=float);score=run.np.asarray(result['score'],dtype=float)
        assert prediction.shape==score.shape==(len(X),) and run.np.isfinite(prediction).all() and run.np.isfinite(score).all() and (score>0).all()
        # Reproduce the original own-validation batch. Slicing scores computed
        # in the full-query batch can differ by floating-point roundoff.
        params=list(run.ParameterGrid(p['tuning']['grid']))[result['candidate']]
        model=run.final_storage.ArrayPipeline(X.to_numpy()[fi][:,chosen],run.np.asarray(result['dual']),
            run.np.asarray(result['statistics']),params)
        member=run.core.prepare_member(model,X.columns[chosen].tolist())
        own_prediction,own_score=run.core.member_prediction_and_score(member,X.iloc[vi])
        scale=run.core.scale_from_validation(y.to_numpy()[vi],own_prediction,own_score)
        run.np.testing.assert_allclose(scale,result['calibration_scale'],rtol=1e-6,atol=1e-10,
            err_msg=f'Cross-platform calibration replay: {dataset}/{variant}/Rec{level}/split{split}/member{j}')
        if h['complete'][split,j]:
            assert h['training_data_sha256'][split,j].decode()==result['training_data_sha256']
            assert run.np.flatnonzero(h['selected_mask'][split,j]).tolist()==chosen.tolist()
            assert int(h['candidate'][split,j])==result['candidate']
            run.np.testing.assert_array_equal(h['dual'][split,j],result['dual'])
            run.np.testing.assert_array_equal(h['prediction'][split,j],prediction)
            run.np.testing.assert_array_equal(h['score'][split,j],score)
            assert float(h['calibration_scale'][split,j])==result['calibration_scale']
            run.np.testing.assert_array_equal(h['statistics'][split,j][chosen],result['statistics'])
            for name in ('fit_index','calibration_index','cv_mse','sfs_cv_mse','sfs_path','sfs_selected_mse'):
                run.np.testing.assert_array_equal(h[name][split,j],result[name])
        else:
            h['elysium_origin_json'][split,j]=json.dumps(result.get('cluster_origin',{}))
            run.store_result(h,(variant,level,split,j),result,p);added+=1
    run.finish_ensemble(h,split,p)
    return added


def snapshot(handles,p,dataset):
    records=[];before={}
    before[dataset]=sum(int(h['complete'][:].sum()) for (d,v,l),h in handles.items() if d==dataset)
    for split in range(150):
        for level in range(1,9):
            for variant in ('avg','sp'):
                missing=run.np.flatnonzero(~handles[dataset,variant,level]['complete'][split]).tolist()
                if missing:records.append(dict(dataset=dataset,variant=variant,level=level,split=split,missing_members=missing))
    value=dict(scientific_protocol_sha256=p['protocol_sha256'],source_worker_sha256=run.core.sha256(HERE/'elysium_orbital_worker.py'),
        created_UTC=run.now(),completed_members_retained=before,records=records)
    path=ROOT/f'TASKS_{dataset}.json';run.write(path,value)
    return path,value


def publish_handoff(path,p,dataset):
    tasks_name=f'TASKS_{dataset}.json';ready_name=f'HANDOFF_READY_{dataset}.json'
    upload(path,tasks_name+'.incoming')
    ready=dict(scientific_protocol_sha256=p['protocol_sha256'],tasks_sha256=run.core.sha256(path),
        job_shards_per_dataset=5,logical_tasks_per_job=2,cpus_per_task=48,UTC=run.now())
    local=ROOT/(ready_name+'.to_publish');run.write(local,ready);upload(local,ready_name+'.incoming')
    code=f'''from pathlib import Path
import hashlib,json
root=Path({REMOTE_PROJECT!r})
ready=json.loads((root/{(ready_name+'.incoming')!r}).read_text())
assert hashlib.sha256((root/{(tasks_name+'.incoming')!r}).read_bytes()).hexdigest()==ready["tasks_sha256"]
(root/{(tasks_name+'.incoming')!r}).replace(root/{tasks_name!r})
(root/{(ready_name+'.incoming')!r}).replace(root/{ready_name!r})
print("HANDOFF_PUBLISHED")
'''
    print(remote(code),flush=True)
    run.write(ROOT/ready_name,ready)
    local.unlink(missing_ok=True)


def update_progress(handles,plan,states,closed=False):
    completed={};ensembles={}
    active=sum(96 for job in states.values() if job['state']=='RUNNING')
    for dataset in ('D1','D2'):
        selected={(v,l):h for (d,v,l),h in handles.items() if d==dataset}
        if not selected:continue
        completed[dataset]=sum(int(h['complete'][:].sum()) for h in selected.values())
        ensembles[dataset]={f'{v}_Rec{l}':int(h['ensemble_complete'][:].sum()) for (v,l),h in selected.items()}
        run.write(run.OUT/dataset/'STATUS.json',dict(dataset=dataset,host=os.uname().nodename,pid=os.getpid(),UTC=run.now(),
            completed_members=completed[dataset],total_members=48000,workers_requested=480,active_cluster_cpus_total=active,
            failures_this_run=0,stopping=False,completed_ensembles=ensembles[dataset],
            state='complete' if closed and completed[dataset]==48000 and all(n==150 for n in ensembles[dataset].values()) else 'running_on_elysium',
            all_packages_closed=closed,plan_sha256=plan['plan_sha256']))
    return completed,ensembles


def monitor():
    ROOT.mkdir(parents=True,exist_ok=True)
    plan=get_plan();p=run.protocol()
    execution=run.read(HERE.parent/'EXECUTION.json')
    stopped_servers={d for d,item in execution.get('dataset_jobs',{}).items()
                     if item.get('server_training_state')=='stopped'}
    with (ROOT/'controller.lock').open('a+') as controller_lock:
        fcntl.flock(controller_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        remote_state=json.loads(remote('from pathlib import Path; import json; root=Path('+repr(REMOTE_PROJECT)+'); print(json.dumps({d:json.loads((root/("HANDOFF_READY_"+d+".json")).read_text()) if (root/("HANDOFF_READY_"+d+".json")).exists() else None for d in ("D1","D2")}))'))
        for dataset,value in remote_state.items():
            if value is not None:
                assert value['scientific_protocol_sha256']==p['protocol_sha256']
                assert value['tasks_sha256']==run.core.sha256(ROOT/f'TASKS_{dataset}.json')
                run.write(ROOT/f'HANDOFF_READY_{dataset}.json',value)
        imported={};cache={};terminal_checks=0
        with ExitStack() as resources:
            handles={};migrated=set()
            while True:
                states=requeue_interrupted(plan,job_states(plan))
                for dataset in ('D1','D2'):
                    if dataset in migrated:continue
                    ready=ROOT/f'HANDOFF_READY_{dataset}.json'
                    ids={str(j['job_id']) for j in plan['jobs'] if j['dataset']==dataset}
                    allocated=any(states.get(j,{}).get('state')=='RUNNING' for j in ids)
                    # Once the user has stopped ICAMS training, stage its
                    # fixed snapshot before allocation; cluster jobs need no
                    # live SSH controller to begin fitting.
                    if not ready.exists() and not allocated and dataset not in stopped_servers:continue
                    if not ready.exists():
                        controller_status('saving_and_stopping_previous_workers',dataset=dataset,jobs=states)
                        stop_current_servers(dataset)
                    handles.update(open_packages(resources,p,dataset))
                    if not ready.exists():
                        incoming=pull()
                        for path in incoming.glob(dataset+'_*.json.gz'):ingest(path,handles,p,cache)
                        tasks,value=snapshot(handles,p,dataset)
                        publish_handoff(tasks,p,dataset)
                        controller_status('dataset_handoff_complete',dataset=dataset,
                            completed_members_retained=value['completed_members_retained'],remaining_ensembles=len(value['records']))
                    migrated.add(dataset)
                added=0
                if handles:
                    incoming=pull()
                    for path in incoming.glob('*.json.gz'):
                        if path.name.split('_',1)[0] not in migrated:continue
                        stat=path.stat();stamp=(stat.st_size,stat.st_mtime_ns)
                        if imported.get(path.name)==stamp:continue
                        added+=ingest(path,handles,p,cache);imported[path.name]=stamp
                    completed,ensembles=update_progress(handles,plan,states)
                else:completed={};ensembles={}
                controller_status('collecting_results' if handles else 'waiting_for_cpu_allocation',
                    migrated_datasets=sorted(migrated),completed_members=completed,newly_imported=added,jobs=states)
                full_members=(set(completed)=={'D1','D2'} and all(n==48000 for n in completed.values()))
                full_ensembles=(set(ensembles)=={'D1','D2'} and all(len(rows)==16 and all(n==150 for n in rows.values()) for rows in ensembles.values()))
                if full_members and full_ensembles:break
                if len(states)==10 and all(v['state'] not in ('PENDING','CONFIGURING','RUNNING','COMPLETING') for v in states.values()):
                    terminal_checks+=1
                    if terminal_checks>=3:
                        raise RuntimeError('Jobs ended with missing members/ensembles after final collection retries; saved HDF5 and cluster checkpoints retained')
                else:terminal_checks=0
                time.sleep(60)
            final_counts=completed;final_ensembles=ensembles
        for dataset in ('D1','D2'):
            run.write(run.OUT/dataset/'STATUS.json',dict(dataset=dataset,host=os.uname().nodename,pid=os.getpid(),UTC=run.now(),
                completed_members=final_counts[dataset],total_members=48000,failures_this_run=0,stopping=False,
                completed_ensembles=final_ensembles[dataset],state='complete',all_packages_closed=True,plan_sha256=plan['plan_sha256']))
        controller_status('auditing_complete_results',completed_members=final_counts)
        for dataset in ('D1','D2'):
            subprocess.run([sys.executable,str(HERE/'analyze_orbitals.py'),'analyze','--dataset',dataset],check=True)
        controller_status('complete',completed_members=final_counts)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['start','run'])
    args=parser.parse_args()
    if args.action=='start':
        get_plan();ROOT.mkdir(parents=True,exist_ok=True)
        with (ROOT/'controller.lock').open('a+') as guard:fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with (ROOT/'controller.log').open('ab',buffering=0) as output:
            process=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'run'],
                stdin=subprocess.DEVNULL,stdout=output,stderr=subprocess.STDOUT,start_new_session=True)
        run.write(ROOT/'CONTROLLER_LAUNCH.json',dict(pid=process.pid,host=os.uname().nodename,UTC=run.now()))
        print('Elysium controller started',process.pid,flush=True)
    else:
        retries=0
        while True:
            try:
                monitor()
                break
            except RemoteTransportError as exc:
                # monitor's ExitStack closes every HDF5 handle and releases
                # writer locks before reconnecting. Numerical/audit errors
                # remain fatal and are never treated as connection failures.
                retries+=1
                saved={}
                for dataset in ('D1','D2'):
                    path=run.OUT/dataset/'STATUS.json'
                    if path.exists():saved[dataset]=run.read(path).get('completed_members')
                controller_status('waiting_for_cluster_connection',connection_retries=retries,
                    retry_seconds=60,completed_members=saved,error=str(exc))
                time.sleep(60)
            except Exception:
                controller_status('error',error=run.traceback.format_exc())
                raise


if __name__=='__main__':main()
