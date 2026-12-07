"""Checkpointed corrected-input KRR, followed by dependent native SISSO fits.

A rank owns complete outer ensembles, so no checkpoint has multiple writers.
KRR workers use one CPU; each SISSO child uses four of the same allocation's
CPUs. Native scratch is removed after its numerical model has been captured.
"""
from __future__ import annotations
import argparse,concurrent.futures as cf,fcntl,gzip,hashlib,json,os,shutil,signal,subprocess,sys,time,traceback
from pathlib import Path
sys.dont_write_bytecode=True
import rpi_common as common
run,worker=common.run,common.worker
OWNERS={}


def owner(ident,world):
    assert world==10
    result=OWNERS[(ident['dataset'],ident['variant'],ident['level'],ident['split'])]
    assert result in range(world)
    return result


def native_member(dataset,level,split,j,krr_result,p,output):
    X,y=common.data(dataset,'main',level)
    record=p['partitions'][dataset][split]['members'][j]
    fit,val=record['fit_compounds'],record['own_validation_compounds']
    assert set(fit).isdisjoint(val)
    assert (set(fit)|set(val)).isdisjoint(p['partitions'][dataset][split]['test_compounds'])
    names=[X.columns[int(i)] for i in krr_result['selected']]
    assert X.index.get_indexer(fit).tolist()==krr_result['fit_index']
    assert X.index.get_indexer(val).tolist()==krr_result['calibration_index']
    mapping=[dict(p['sisso']['feature_units'][name],feature=name,sisso_name=f'f{i}') for i,name in enumerate(names)]
    inp=dict(dataset=dataset,level=level,split=split,member=j,features=names,mapping=mapping,
        scientific_protocol_sha256=p['protocol_sha256'],native_binary_sha256=p['sisso']['native_binary_sha256'],
        native_CPU_library_sha256=p['sisso']['native_CPU_library_sha256'],
        fit_compounds=fit,validation_compounds=val,fit_targets=y.loc[fit].tolist(),
        validation_targets=y.loc[val].tolist(),compound_ids=X.index.tolist(),
        query_descriptors=X.loc[:,names].to_numpy().tolist(),
        corrected_KRR_member_sha256=hashlib.sha256(worker.canonical(krr_result)).hexdigest())
    inp['input_signature']=hashlib.sha256(worker.canonical(inp)).hexdigest()
    scratch=Path(output)/'native_scratch'/f'{dataset}_r{level:02d}_s{split:03d}_m{j:02d}'
    if scratch.exists():shutil.rmtree(scratch)
    scratch.mkdir(parents=True)
    source=scratch/'INPUT.json';destination=scratch/'RESULT.json'
    run.write(source,inp)
    env=os.environ.copy()
    for key in list(env):
        if key.startswith(('PMI_','PMIX_','OMPI_COMM_WORLD_')):env.pop(key,None)
    env.update(OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
        PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',OCTET_REPO_ROOT=str(common.REPO))
    native_python=env.get('OCTET_SISSO_PYTHON',str(common.REPO/'sisso_env/bin/python'))
    with (scratch/'native.log').open('w') as log:
        result=subprocess.run([native_python,'-u',str(common.HERE/'rpi_sisso_native.py'),
            '--input',str(source.resolve()),'--output',str(destination.resolve())],
            cwd=scratch,env=env,stdout=log,stderr=subprocess.STDOUT)
    if result.returncode!=0 or not destination.exists():
        raise RuntimeError(f'Native SISSO failed ({result.returncode}) at {scratch}: '+(scratch/'native.log').read_text()[-5000:])
    value=run.read(destination)
    assert value['input_signature']==inp['input_signature']
    assert value['scientific_protocol_sha256']==p['protocol_sha256']
    assert value['outer_test_targets_loaded'] is False and value['fixed70_30_used'] is False
    for dim,outcome in value['dimensions'].items():
        if outcome['passed']:
            assert len(outcome['prediction'])==len(X) and len(outcome['score'])==len(X)
            assert outcome['calibration']['calibration_scale']>0
    passed=all(v['passed'] for v in value['dimensions'].values())
    if passed:shutil.rmtree(scratch)
    return value


def run_sisso(args,records,p,rank):
    output=args.output
    (output/'sisso_members').mkdir(parents=True,exist_ok=True)
    lock_path=output/'locks'/f'SISSO_{args.dataset}_rank{rank:02d}.lock'
    with lock_path.open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assigned=[r for r in records if r['variant']=='main' and r['owner_rank']==rank]
        assigned.sort(key=lambda r:(r['level'],r['split']))
        native_workers=max(1,args.workers//4)
        cache={};krr_cache={};done=0;fresh=0;failed=0;stopping=[False];last=[0.]
        total=20*len(assigned);started=time.monotonic()
        def stop(*unused):stopping[0]=True
        for s in (signal.SIGTERM,signal.SIGINT):signal.signal(s,stop)
        def package(level,split):
            key=(level,split)
            if key not in cache:
                path=output/'sisso_members'/f'{args.dataset}_r{level:02d}_s{split:03d}.json.gz'
                if path.exists():
                    value=json.loads(gzip.decompress(path.read_bytes()));expected=value.pop('payload_sha256')
                    assert hashlib.sha256(worker.canonical(value)).hexdigest()==expected
                    assert value['scientific_protocol_sha256']==p['protocol_sha256']
                    assert value['dataset']==args.dataset and value['level']==level and value['split']==split
                else:value=dict(format='octet_rpi_corrected_SISSO_members_v1',dataset=args.dataset,level=level,
                    split=split,scientific_protocol_sha256=p['protocol_sha256'],members={})
                cache[key]=value
            return cache[key]
        def tasks():
            nonlocal done,failed
            for record in assigned:
                level,split=record['level'],record['split'];value=package(level,split)
                ident=worker.identity(args.dataset,'main',level,split)
                krr=worker.load_package(worker.package_path(output,ident),p,ident)
                assert len(krr['members'])==20
                krr_cache[level,split]=krr
                for j in range(20):
                    if str(j) in value['members']:
                        done+=1;failed+=int(not all(d['passed'] for d in value['members'][str(j)]['dimensions'].values()))
                    else:yield level,split,j,krr['members'][str(j)]
                if len(value['members'])==20:
                    cache.pop((level,split),None);krr_cache.pop((level,split),None)
        def report(state):
            value=dict(dataset=args.dataset,rank=rank,world=10,stage='SISSO',state=state,UTC=run.now(),
                job_id=os.environ.get('SLURM_JOB_ID'),host=os.uname().nodename,native_workers=native_workers,
                CPUs_per_native_fit=4,requested_members=total,completed_members=done,fitted_this_session=fresh,
                failed_members=failed,elapsed_seconds=time.monotonic()-started,
                scientific_protocol_sha256=p['protocol_sha256'])
            run.write(output/'progress'/f'SISSO_{args.dataset}_rank{rank:02d}.json',value)
            print(json.dumps(value),flush=True);last[0]=time.monotonic()
        report('starting')
        iterator=iter(tasks())
        with cf.ThreadPoolExecutor(max_workers=native_workers) as pool:
            pending={}
            def fill():
                while not stopping[0] and len(pending)<native_workers:
                    try:level,split,j,result=next(iterator)
                    except StopIteration:break
                    future=pool.submit(native_member,args.dataset,level,split,j,result,p,output)
                    pending[future]=(level,split,j)
            fill()
            while pending:
                finished,_=cf.wait(pending,timeout=30,return_when=cf.FIRST_COMPLETED)
                for future in finished:
                    level,split,j=pending.pop(future)
                    try:
                        result=future.result();value=package(level,split)
                        assert str(j) not in value['members']
                        result['cluster_origin']=dict(job_id=os.environ.get('SLURM_JOB_ID'),rank=rank,UTC=run.now())
                        value['members'][str(j)]=result
                        worker.save_package(output/'sisso_members'/f'{args.dataset}_r{level:02d}_s{split:03d}.json.gz',value)
                        done+=1;fresh+=1
                        failed+=int(not all(d['passed'] for d in result['dimensions'].values()))
                        if len(value['members'])==20:cache.pop((level,split),None);krr_cache.pop((level,split),None)
                    except Exception:
                        stopping[0]=True
                        print('SISSO_FAILURE',level,split,j,traceback.format_exc(),flush=True)
                if time.monotonic()-last[0]>=30:report('draining' if stopping[0] else 'running')
                fill()
        assert done==total, 'Incomplete SISSO stage; valid completed member checkpoints retained'
        report('complete' if failed==0 else 'complete_with_failed_members')


def main():
    p=common.protocol()
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--tasks',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--dataset',required=True);parser.add_argument('--job-shard',type=int,required=True)
    parser.add_argument('--job-shards',type=int,default=5);parser.add_argument('--workers',type=int,default=48)
    args,_=parser.parse_known_args()
    assert args.job_shards==5 and int(os.environ['SLURM_NTASKS'])==2
    rank=args.job_shard*2+int(os.environ['SLURM_PROCID'])
    taskmap=run.read(args.tasks)
    assert taskmap['scientific_protocol_sha256']==p['protocol_sha256']
    for record in taskmap['records']:
        assert record['dataset']==args.dataset
        OWNERS[(args.dataset,record['variant'],record['level'],record['split'])]=record['owner_rank']
    worker.owner=owner
    gate=run.read(args.output/'gate/PASSED.json')
    assert gate['passed'] and gate['scientific_protocol_sha256']==p['protocol_sha256']
    worker.main()
    run_sisso(args,taskmap['records'],p,rank)

if __name__=='__main__':main()
