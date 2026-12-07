"""Run domain-aware SISSO; freeze validation-only weights before test scoring."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,os,subprocess,time
import pandas as pd
from trial_common import SISSO_ROOT,DATASET,PYTHON,read,write,sha

def checkpoint(level,split,j):return SISSO_ROOT/f'level_{level:02d}/checkpoints/split_{split:03d}/member_{j:02d}'

def job(task,threads):
    level,split,j=task;folder=checkpoint(level,split,j);folder.mkdir(parents=True,exist_ok=True)
    if (folder/'COMPLETE.json').exists():
        m=read(folder/'COMPLETE.json')
        assert m['input_signature']==sha(SISSO_ROOT/f'level_{level:02d}/TRIAL_SPECIFICATION.json')+':'+sha(SISSO_ROOT/f'level_{level:02d}/inputs/split_{split:03d}.json')
        return dict(level=level,split=split,member=j,reused=True,returncode=0,completed_marker=True,dimension_failures=sum(not o['passed'] for o in m['dimensions'].values()))
    env=os.environ.copy();env.update(OCTET_SISSO_LEVEL=str(level),OMP_NUM_THREADS=str(threads),OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    log=folder/'worker.log'
    with log.open('w') as output:
        try:
            process=subprocess.run([PYTHON,'-u','-B',str(SISSO_ROOT/'code/run_member.py'),'--split',str(split),'--member',str(j)],
                cwd=folder,env=env,stdout=output,stderr=subprocess.STDOUT,timeout=3600)
            code=process.returncode
        except subprocess.TimeoutExpired:code=124
    marker=folder/'COMPLETE.json';passed=marker.exists() and all(o['passed'] for o in read(marker)['dimensions'].values())
    if passed:log.unlink(missing_ok=True)
    elif log.exists():
        data=log.read_bytes();log.write_bytes(data[-65536:])
    if not marker.exists() and not (folder/'FAILED.json').exists():write(folder/'FAILED.json',dict(returncode=code,phase='worker_timeout_or_abnormal_exit'))
    failures=sum(not o['passed'] for o in read(marker)['dimensions'].values()) if marker.exists() else 2
    return dict(level=level,split=split,member=j,reused=False,returncode=code,all_dimensions_passed=passed,completed_marker=marker.exists(),dimension_failures=failures)

def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=3);p.add_argument('--threads',type=int,default=4)
    p.add_argument('--pilot',action='store_true');a=p.parse_args()
    assert a.workers>=1 and a.threads>=1 and a.workers*a.threads<=16
    os.nice(15)
    spec=read(SISSO_ROOT/'CAMPAIGN_SPECIFICATION.json');assert read(SISSO_ROOT/'BOUNDARIES_VERIFIED.json')['passed']
    for name,digest in spec['code_sha256'].items():assert sha(SISSO_ROOT/'code'/name)==digest,name
    assert sha(SISSO_ROOT/'inputs/descriptors.csv')==spec['descriptors_sha256']
    assert sha(SISSO_ROOT/'DOMAIN_POLICY.json')==spec['domain_policy_sha256']
    assert sha(SISSO_ROOT/'WEIGHT_PROTOCOL.json')==spec['weight_protocol_sha256']
    if a.pilot:tasks=[(level,0,0) for level in range(9)]+[(4,0,j) for j in range(1,20)]
    else:
        assert read(SISSO_ROOT/'PILOT_PASSED.json')['passed']
        assert read(SISSO_ROOT/'PILOT_ENSEMBLE_VERIFIED.json')['passed']
        tasks=[(level,split,j) for split in range(150) for level in range(9) for j in range(20)]
    start=time.monotonic();records=[]
    write(SISSO_ROOT/('PILOT_LAUNCH.json' if a.pilot else 'LAUNCH.json'),dict(dataset=DATASET,host=os.uname().nodename,pid=os.getpid(),workers=a.workers,threads=a.threads,started_UTC=datetime.now(timezone.utc).isoformat(),tasks=len(tasks)))
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for future in as_completed([pool.submit(job,t,a.threads) for t in tasks]):
            r=future.result();records.append(r)
            if a.pilot or len(records)%20==0:
                progress=dict(dataset=DATASET,stage='pilot' if a.pilot else 'training_and_own_validation_MSE',attempted_members=len(records),planned_members=len(tasks),
                    completed_markers=sum(q['completed_marker'] for q in records),
                    worker_errors=sum(q['returncode']!=0 for q in records),dimension_failures=sum(q['dimension_failures'] for q in records),elapsed_seconds=time.monotonic()-start)
                write(SISSO_ROOT/('PILOT_PROGRESS.json' if a.pilot else 'PROGRESS.json'),progress)
                print(DATASET,'MEMBERS',len(records),'/',len(tasks),'seconds',round(time.monotonic()-start),'errors',progress['worker_errors'],flush=True)
    if a.pilot:
        assert all(r['returncode']==0 for r in records)
        assert all((checkpoint(*t)/'COMPLETE.json').exists() and all(o['passed'] for o in read(checkpoint(*t)/'COMPLETE.json')['dimensions'].values()) for t in tasks)
        env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
        subprocess.run([PYTHON,'-B',str(SISSO_ROOT/'code/verify_pilot.py')],env=env,cwd=SISSO_ROOT,check=True)
        write(SISSO_ROOT/'PILOT_PASSED.json',dict(passed=True,dataset=DATASET,levels=9,records=records,seconds=time.monotonic()-start,code_sha256=spec['code_sha256']))
        return
    frozen={}
    for level,split,j in tasks:
        folder=checkpoint(level,split,j)
        for dim in [2,3]:
            path=folder/f'MODEL_{dim}D.json'
            if path.exists():frozen[str(path.relative_to(SISSO_ROOT))]=sha(path)
    write(SISSO_ROOT/'ALL_MEMBERS_FROZEN.json',dict(frozen_before_outer_scoring=True,planned_members=27000,attempted_members=len(tasks),model_sha256=frozen))
    env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
    subprocess.run([PYTHON,'-B',str(SISSO_ROOT/'code/freeze_weights.py')],env=env,cwd=SISSO_ROOT,check=True)
    for level in range(9):
        env=os.environ.copy();env.update(OCTET_SISSO_LEVEL=str(level),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
        subprocess.run([PYTHON,'-B',str(SISSO_ROOT/'code/aggregate_results.py')],env=env,cwd=SISSO_ROOT,check=True)
    assert all(sha(SISSO_ROOT/path)==digest for path,digest in frozen.items())
    weights_frozen=read(SISSO_ROOT/'ALL_ENSEMBLE_WEIGHTS_FROZEN.json')
    assert all(sha(SISSO_ROOT/path)==digest for path,digest in weights_frozen['ensemble_sha256'].items())
    results=SISSO_ROOT/'results';results.mkdir(exist_ok=True)
    for name in ['PER_SPLIT_METRICS.csv','SUMMARY_ALL_METRICS.csv','ALL_SPLIT_STATUS.csv']:
        frames=[pd.read_csv(SISSO_ROOT/f'level_{level:02d}/results/{name}') for level in range(9)]
        pd.concat(frames,ignore_index=True).to_csv(results/name,index=False)
    status=pd.read_csv(results/'ALL_SPLIT_STATUS.csv');complete=int((status.status=='complete').sum())
    write(SISSO_ROOT/'CAMPAIGN_FINISHED.json',dict(dataset=DATASET,attempted_native_member_fits=27000,planned_ensembles_2D_3D=2700,completed_ensembles=complete,
        failed_or_missing_ensembles=2700-complete,all150_complete_every_level_and_dimension=complete==2700,
        seconds=time.monotonic()-start,fixed70_30_used=False,negative_R2_retained=True,
        weights_validation_only=True,query_dependent_weights=False,
        domain_policy_sha256=spec['domain_policy_sha256'],weight_protocol_sha256=spec['weight_protocol_sha256'],
        finished_UTC=datetime.now(timezone.utc).isoformat()))
    print(DATASET,'SISSO_CAMPAIGN_FINISHED',complete,'/2700 ensembles',flush=True)

if __name__=='__main__':main()
