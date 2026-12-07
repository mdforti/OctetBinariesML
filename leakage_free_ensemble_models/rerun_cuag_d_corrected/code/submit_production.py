"""Submit the ten CPU allocations only after the actual-allocation gate passes."""
import argparse,fcntl,json,os,subprocess,time,traceback
from pathlib import Path
import rpi_common as common
run=common.run


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--gate-job',required=True);parser.add_argument('--wait',action='store_true')
    args=parser.parse_args();p=common.protocol();output=Path(p['output'])
    lock_path=output/'submission.lock'
    with lock_path.open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        gate=output/'gate/PASSED.json'
        while not gate.exists():
            if not args.wait:raise RuntimeError('Actual-allocation gate has not passed')
            r=subprocess.run(['squeue','-h','-j',args.gate_job,'-o','%T'],capture_output=True,text=True,check=True)
            if not r.stdout.strip():
                time.sleep(3)
                if gate.exists():break
                raise RuntimeError('Gate job ended without PASSED.json; bulk submission blocked')
            print('WAITING_FOR_GATE',args.gate_job,r.stdout.strip(),run.now(),flush=True)
            time.sleep(30)
        report=run.read(gate)
        assert report['passed'] and report['job_id']==args.gate_job
        assert report['scientific_protocol_sha256']==p['protocol_sha256']
        assert len(report['original_reproductions'])==40
        assert len(report['corrected_and_native_checks'])==4
        common.protocol() # Refuse a source change after the gate.
        manifest=output/'PRODUCTION_SUBMISSION.json'
        if manifest.exists():
            record=run.read(manifest)
            assert record['scientific_protocol_sha256']==p['protocol_sha256']
        else:record=dict(scientific_protocol_sha256=p['protocol_sha256'],gate_job_id=args.gate_job,
            gate_passed_UTC=report['UTC'],production_jobs=[],resource_limit=dict(jobs=10,CPUs=960),
            nodes_per_job=1,tasks_per_job=2,CPUs_per_task=48,
            KRR_members=54000,native_SISSO_searches=54000,SISSO_dimensions=[2,3],
            partition='think_cpu_filler,fat_cpu_filler',checkpointed_filler_requeue=True)
        for ds in ('D1','D2'):
            for shard in range(5):
                if any(j['dataset']==ds and j['shard']==shard for j in record['production_jobs']):continue
                taskmap=run.read(common.HERE/f'TASKS_{ds}.json')
                assert taskmap['scientific_protocol_sha256']==p['protocol_sha256']
                result=subprocess.run(['sbatch','--parsable','--dependency=afterok:'+args.gate_job,
                    '--kill-on-invalid-dep=yes','--job-name',f'oct_cuag_{ds}_{shard}',
                    str(common.HERE/'production.sbatch'),ds,str(shard)],capture_output=True,text=True,check=True)
                job=result.stdout.strip().split(';')[0];assert job.isdigit(),result.stdout
                record['production_jobs'].append(dict(dataset=ds,shard=shard,job_id=job,submitted_UTC=run.now()))
                run.write(manifest,record)
                print('PRODUCTION_SUBMITTED',ds,shard,job,flush=True)
        assert len(record['production_jobs'])==10
        record['all_submitted']=True;record['UTC']=run.now();run.write(manifest,record)
        print(json.dumps(record),flush=True)

if __name__=='__main__':
    try:main()
    except Exception:
        print('SUBMISSION_BLOCKED',traceback.format_exc(),flush=True)
        raise
