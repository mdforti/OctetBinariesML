"""Watch the ten shards; recover cluster interruption without rerunning completed members.

Never resurrect user-cancelled jobs, and never retry a scientific/model error.
Checkpointed filler requeue normally keeps the same job ID. A replacement is
submitted only after a recoverable terminal state is absent from the live queue.
"""
import fcntl,json,os,subprocess,time,traceback
from pathlib import Path
import rpi_common as c
run=c.run
ACTIVE={'PENDING','CONFIGURING','RUNNING','COMPLETING','SUSPENDED','RESIZING'}
RECOVERABLE={'TIMEOUT','NODE_FAIL','BOOT_FAIL','PREEMPTED','REVOKED'}


def main():
    p=c.protocol();out=Path(p['output']);manifest=out/'PRODUCTION_SUBMISSION.json'
    with (out/'monitor.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not manifest.exists() or not run.read(manifest).get('all_submitted'):
            print('WAITING_FOR_BULK_SUBMISSION',run.now(),flush=True);time.sleep(60)
        while True:
            c.protocol()
            plan=run.read(manifest);assert plan['scientific_protocol_sha256']==p['protocol_sha256']
            ids=[j['job_id'] for j in plan['production_jobs']]
            live=subprocess.run(['squeue','-h','-j',','.join(ids),'-o','%i|%T'],capture_output=True,text=True,check=True)
            live_states=dict(line.strip().split('|',1) for line in live.stdout.splitlines() if line.strip())
            history=subprocess.run(['sacct','-X','-n','-P','-j',','.join(ids),'-o','JobIDRaw,State,ExitCode'],capture_output=True,text=True,check=True)
            states={}
            for line in history.stdout.splitlines():
                fields=line.strip().split('|')
                if len(fields)>=3 and fields[0] in ids:states[fields[0]]=dict(state=fields[1].split()[0].rstrip('+'),exit_code=fields[2])
            for job in ids:
                if job in live_states:states[job]=dict(state=live_states[job],exit_code=None)
            replacements=[];blocked=[]
            for entry in plan['production_jobs']:
                job=entry['job_id'];record=states.get(job,dict(state='ACCOUNTING_PENDING',exit_code=None))
                state=record['state']
                if state in ACTIVE or state=='ACCOUNTING_PENDING':continue
                recover=state in RECOVERABLE
                if state=='FAILED' and record['exit_code']=='75:0':
                    log=out/'logs'/f"oct_cuag_{entry['dataset']}_{entry['shard']}_{job}.out"
                    text=log.read_text() if log.exists() else ''
                    recover=('RPI_REQUEUE_FAILED' in text and 'FIT_OR_CHECKPOINT_FAILURE' not in text and 'SISSO_FAILURE' not in text)
                if recover:replacements.append((entry,record))
                elif state!='COMPLETED':blocked.append(dict(job_id=job,dataset=entry['dataset'],shard=entry['shard'],**record))
            if replacements:
                with (out/'submission.lock').open('a+') as submit_lock:
                    fcntl.flock(submit_lock,fcntl.LOCK_EX)
                    current=run.read(manifest)
                    for entry,state in replacements:
                        slot=next(j for j in current['production_jobs'] if j['dataset']==entry['dataset'] and j['shard']==entry['shard'])
                        if slot['job_id']!=entry['job_id']:continue
                        # Re-check the live queue immediately before mutation.
                        query=subprocess.run(['squeue','-h','-j',entry['job_id'],'-o','%T'],capture_output=True,text=True,check=True)
                        if query.stdout.strip():continue
                        result=subprocess.run(['sbatch','--parsable','--job-name',f"oct_cuag_{entry['dataset']}_{entry['shard']}",
                            str(c.HERE/'production.sbatch'),entry['dataset'],str(entry['shard'])],capture_output=True,text=True,check=True)
                        replacement=result.stdout.strip().split(';')[0];assert replacement.isdigit()
                        current.setdefault('interruption_history',[]).append(dict(**entry,terminal=state,replacement_job_id=replacement,UTC=run.now()))
                        slot.update(job_id=replacement,submitted_UTC=run.now(),resumed_from_member_checkpoints=True)
                        run.write(manifest,current)
                        print('RECOVERED_CLUSTER_INTERRUPTION',entry['job_id'],replacement,flush=True)
                time.sleep(60);continue
            progress=[]
            for ds in ('D1','D2'):
                for rank in range(10):
                    path=out/'progress'/f'SISSO_{ds}_rank{rank:02d}.json'
                    if path.exists():progress.append(run.read(path))
            all_completed=len(states)==10 and all(v['state']=='COMPLETED' for v in states.values())
            all_stages=len(progress)==20 and all(v['state'] in ('complete','complete_with_failed_members') for v in progress)
            failures=sum(v['failed_members'] for v in progress)
            if all_completed and not all_stages:blocked.append(dict(state='INCOMPLETE_STAGE_REPORTS',finished_ranks=len(progress)))
            phase=('complete_with_failed_members' if failures else 'complete') if all_completed and all_stages else 'needs_attention' if blocked else 'running_or_queued'
            value=dict(UTC=run.now(),state=phase,scientific_protocol_sha256=p['protocol_sha256'],jobs=states,
                blocked_shards=blocked,SISSO_finished_ranks=sum(v['state'] in ('complete','complete_with_failed_members') for v in progress),
                SISSO_failed_members=sum(v['failed_members'] for v in progress),
                originals_preserved=True,CPUs_requested_per_active_shard=96)
            run.write(out/'MONITOR_STATUS.json',value);print(json.dumps(value),flush=True)
            if phase in ('complete','complete_with_failed_members'):return
            if blocked and not any(v['state'] in ACTIVE for v in states.values()):return
            time.sleep(120)

if __name__=='__main__':
    try:main()
    except Exception:
        print('MONITOR_STOPPED',traceback.format_exc(),flush=True)
        raise
