"""Real-allocation reproduction, corrected-input and SISSO deployment gate."""
from __future__ import annotations
import argparse,concurrent.futures as cf,json,multiprocessing as mp,os,sys,time
from pathlib import Path
sys.dont_write_bytecode=True
import rpi_common as common
from rpi_worker import native_member
run=common.run


def old_member(task):
    ds,level,j=task;p=common.protocol()
    X,y=common.data(ds,'main',level,corrected=False)
    partition=p['partitions'][ds][0];record=partition['members'][j]
    fit,val=record['fit_compounds'],record['own_validation_compounds']
    result,selection,model=run.fit_member(X.loc[fit],y.loc[fit],X.loc[val],y.loc[val],X,level,p['tuning']['grid'])
    return task,dict(features=selection['features'],parameters=model.named_steps['krr'].get_params(),
        prediction=result['prediction'].tolist(),score=result['score'].tolist(),
        calibration_scale=result['calibration_scale'],elapsed_seconds=result['elapsed_seconds'])


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);parser.add_argument('--workers',type=int,default=16)
    args=parser.parse_args()
    assert os.environ.get('SLURM_JOB_ID') and len(os.sched_getaffinity(0))>=args.workers
    p=common.protocol();args.output.mkdir(parents=True,exist_ok=True)
    assert run.versions()==p['versions']
    expected=run.read(common.HERE/'GATE_EXPECTED.json')
    checks=[];tasks=[(ds,lev,j) for ds,lev in [('D1',4),('D2',6)] for j in range(20)]
    with cf.ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn')) as pool:
        futures=[pool.submit(old_member,t) for t in tasks]
        for future in cf.as_completed(futures):
            task,result=future.result();ds,level,j=task
            original=expected[ds]['members'][j]
            assert result['features']==original['features'], (task,'SFS mismatch')
            for name,value in original['params'].items():assert result['parameters'][name]==value,(task,name)
            for key in ('prediction','score','calibration_scale'):
                run.np.testing.assert_allclose(result[key],original[key],rtol=1e-8,atol=2e-10,err_msg=f'{task} {key}')
            checks.append(dict(dataset=ds,level=level,member=j,original_features_parameters_predictions_scores_scale_reproduced=True,
                maximum_prediction_difference=float(run.np.max(run.np.abs(run.np.asarray(result['prediction'])-original['prediction']))),
                elapsed_seconds=result['elapsed_seconds']))
            print('ORIGINAL_REPRODUCED',task,result['elapsed_seconds'],flush=True)
    assert len(checks)==40
    corrected=[]
    for ds,variant,level in [('D1','main',4),('D2','main',6),('D1','main',8),('D2','main',8)]:
        run.initialize_worker(ds,p)
        task,result=run.task_worker((variant,level,0,0))
        result=common.worker.plain(result)
        common.reconstruct(ds,variant,level,result)
        ident=common.worker.identity(ds,variant,level,0)
        value=dict(format='octet_orbital_members_v1',scientific_protocol_sha256=p['protocol_sha256'],ensemble=ident,members={'0':result})
        path=common.worker.package_path(args.output,ident);common.worker.save_package(path,value)
        assert common.worker.load_package(path,p,ident)['members']['0']==result
        item=dict(dataset=ds,variant=variant,level=level,corrected_fit_and_model_roundtrip=True,seconds=result['elapsed_seconds'])
        if variant=='main':
            sisso=native_member(ds,level,0,0,result,p,args.output)
            assert all(d['passed'] for d in sisso['dimensions'].values()),sisso
            item['native_SISSO_2D_3D_prediction_and_current_weighting_passed']=True
            run.write(args.output/f'SISSO_{ds}.json',sisso)
        corrected.append(item);print('CORRECTED_GATE',json.dumps(item),flush=True)
    report=dict(passed=True,scientific_protocol_sha256=p['protocol_sha256'],UTC=run.now(),
        job_id=os.environ['SLURM_JOB_ID'],hostname=os.uname().nodename,
        original_reproductions=checks,corrected_and_native_checks=corrected,
        outer_test_targets_excluded_from_fitting_and_calibration=True,fixed70_30_used=False)
    run.write(args.output/'PASSED.json',report)
    print('RPI_GATE_PASSED',p['protocol_sha256'],flush=True)

if __name__=='__main__':main()
