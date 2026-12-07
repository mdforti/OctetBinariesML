"""Test dependent continuation and collector gating without contacting Slurm."""
import copy,json,os,tempfile
from pathlib import Path
import continue_pc2 as c

def main():
    calls=[];counter=[50000]
    def fake(args):
        calls.append(args)
        if args[:4]==['scontrol','show','partition','normal']:return 'PartitionName=normal DefaultTime=04:00:00'
        if args[0]=='sbatch':counter[0]+=1;return str(counter[0])
        if args[:3]==['scontrol','show','job']:return 'JobState=PENDING Reason=JobHeldUser'
        return ''
    c.command=fake;c.verify_manifest=lambda root:'test_digest'
    old=os.environ.copy()
    try:
        with tempfile.TemporaryDirectory(prefix='octet_scheduler_verify_') as folder:
            root=Path(folder);(root/'plan').mkdir();(root/'progress').mkdir();(root/'analysis').mkdir()
            path=root/'plan/PRODUCTION_SUBMISSION.json'
            initial=dict(execution_manifest_sha256='test_digest',current_rank_jobs={str(i):'40000_'+str(i) for i in range(10)},
                verification_current_job_id='40001',completed_ranks={},continuations=[])
            c.atomic(path,initial)
            os.environ.update(SLURM_ARRAY_JOB_ID='40000',SLURM_ARRAY_TASK_ID='0',SLURM_JOB_ID='40000')
            c.atomic(root/'progress/rank_00.json',dict(state='scheduler_checkpointed'))
            c.handle(root,'fitting',75,0)
            state=json.loads(path.read_text());assert state['current_rank_jobs']['0']=='50001_0'
            args=next(v for v in calls if v[0]=='sbatch')
            assert '--dependency=afterok:40000_0' in args and '--array=0' in args and '--time=04:00:00' in args and '--hold' in args
            assert not any(v[:2]==['scontrol','release'] and v[-1]=='40001' for v in calls)
            n=len(calls)
            for status in [1,143]:
                try:c.handle(root,'fitting',status,0)
                except AssertionError:pass
                else:raise AssertionError('Failure/cancellation accepted')
            assert len(calls)==n
            for rank in range(10):
                state=json.loads(path.read_text());job=state['current_rank_jobs'][str(rank)];master,element=job.split('_')
                os.environ.update(SLURM_ARRAY_JOB_ID=master,SLURM_ARRAY_TASK_ID=element,SLURM_JOB_ID=master)
                c.atomic(root/'progress'/('rank_%02d.json'%rank),dict(state='complete',completed_members=5400))
                c.handle(root,'fitting',0,rank)
                if rank<9:assert not any(v==['scontrol','release','40001'] for v in calls)
            assert calls[-2]==['scontrol','update','JobId=40001','Dependency=afterok:40000_9']
            assert calls[-1]==['scontrol','release','40001']
            os.environ.pop('SLURM_ARRAY_TASK_ID');os.environ.pop('SLURM_ARRAY_JOB_ID');os.environ['SLURM_JOB_ID']='40001'
            c.handle(root,'verification',75)
            state=json.loads(path.read_text());assert state['verification_current_job_id']=='50002'
            args=[v for v in calls if v[0]=='sbatch'][-1]
            assert '--dependency=afterok:40001' in args and not any(v.startswith('--array=') for v in args)
            os.environ['SLURM_JOB_ID']='50002';c.atomic(root/'analysis/FINAL_VERIFIED.json',dict(passed=True))
            c.handle(root,'verification',0);assert json.loads(path.read_text())['stage']=='verified_complete'
    finally:os.environ.clear();os.environ.update(old)
    print(json.dumps(dict(passed=True,checks=['successors wait for successful predecessors','scheduler default read live','one successor rank only',
        'failure/cancellation cannot submit','collector stays held until all ten ranks complete','verification continuation and completion'],
        scheduler_mutations_performed=0)))
if __name__=='__main__':main()
