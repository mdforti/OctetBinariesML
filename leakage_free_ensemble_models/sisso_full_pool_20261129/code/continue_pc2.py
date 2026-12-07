"""Continue assigned CPU work after a scheduler checkpoint; never after cancellation.

PC2 disallows Slurm requeue. Each successor waits for its successful predecessor.
The verification job remains held without resources until every fitting rank is done.
"""
import argparse,datetime,fcntl,hashlib,json,os,re,subprocess
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def atomic(path,value):
    temp=path.with_name(path.name+'.pending')
    with temp.open('w') as stream:
        json.dump(value,stream,indent=2);stream.write('\n');stream.flush();os.fsync(stream.fileno())
    os.replace(temp,path)
def command(args):
    value=subprocess.run(args,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,timeout=60)
    if value.returncode:raise RuntimeError(str(args)+': '+value.stderr)
    return value.stdout.strip()
def current_job():
    if 'SLURM_ARRAY_TASK_ID' in os.environ:return os.environ['SLURM_ARRAY_JOB_ID']+'_'+os.environ['SLURM_ARRAY_TASK_ID']
    return os.environ['SLURM_JOB_ID']
def default_time():
    value=command(['scontrol','show','partition','normal','-o'])
    return re.search(r'\bDefaultTime=(\S+)',value).group(1)
def verify_manifest(root):
    path=root/'code/EXECUTION_MANIFEST.json'
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest==os.environ['OCTET_EXECUTION_SHA256'],'Execution manifest changed'
    value=json.loads(path.read_text())
    for name,expected in value['code_sha256'].items():
        assert hashlib.sha256((root/'code'/name).read_bytes()).hexdigest()==expected,name
    return digest

def handle(root,kind,exit_code,rank=None):
    assert exit_code in [0,75],'Failures and cancellations cannot start a successor'
    digest=verify_manifest(root);job=current_job()
    state_path=root/'plan/PRODUCTION_SUBMISSION.json'
    with (root/'plan/continuation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        state=json.loads(state_path.read_text());assert state['execution_manifest_sha256']==digest
        if kind=='fitting':
            assert rank in range(10)
            key=str(rank);assert state['current_rank_jobs'][key]==job,(key,job)
            progress=json.loads((root/'progress'/('rank_%02d.json'%rank)).read_text())
            if exit_code==75:assert progress['state']=='scheduler_checkpointed',progress
            else:assert progress['state']=='complete' and progress['completed_members']==5400,progress
        else:
            assert kind=='verification' and state['verification_current_job_id']==job
            if exit_code==0:
                final=json.loads((root/'analysis/FINAL_VERIFIED.json').read_text());assert final['passed'],final
        if exit_code==75:
            name='pc2_production.sbatch' if kind=='fitting' else 'pc2_collect.sbatch'
            args=['sbatch','--parsable','--hold','--dependency=afterok:'+job,'--time='+default_time()]
            if kind=='fitting':args.append('--array='+str(rank))
            args.append(str(root/'code'/name))
            master=command(args).split(';')[0];assert re.fullmatch(r'[0-9]+',master),master
            successor=master+'_'+str(rank) if kind=='fitting' else master
            record=dict(UTC=utc(),kind=kind,rank=rank,predecessor=job,successor=successor,
                scheduler_checkpoint_only=True,reason='Continue remaining assigned work; PC2 disallows requeue')
            state.setdefault('continuations',[]).append(record)
            if kind=='fitting':state['current_rank_jobs'][str(rank)]=successor
            else:state['verification_current_job_id']=successor
            atomic(state_path,state)
            command(['scontrol','release',master])
            print(json.dumps(record),flush=True)
        elif kind=='fitting':
            state.setdefault('completed_ranks',{})[str(rank)]=dict(job=job,UTC=utc(),native_processes_exited=True)
            atomic(state_path,state)
            if len(state['completed_ranks'])==10:
                collector=state['verification_current_job_id']
                info=command(['scontrol','show','job',collector,'-o'])
                assert 'JobState=PENDING' in info and 'JobHeldUser' in info,info
                command(['scontrol','update','JobId='+collector,'Dependency=afterok:'+job])
                command(['scontrol','release',collector])
                state['verification_released_UTC']=utc();state['verification_waits_for_final_rank_job']=job
                atomic(state_path,state)
            print(json.dumps(dict(kind=kind,rank=rank,completed_ranks=len(state['completed_ranks']),job=job)),flush=True)
        else:
            state['verification_completed_UTC']=utc();state['stage']='verified_complete';atomic(state_path,state)
            print(json.dumps(dict(kind=kind,job=job,stage='verified_complete')),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--kind',choices=['fitting','verification'],required=True)
    p.add_argument('--exit-code',type=int,required=True);p.add_argument('--rank',type=int);a=p.parse_args()
    handle(ROOT,a.kind,a.exit_code,a.rank)
if __name__=='__main__':main()
