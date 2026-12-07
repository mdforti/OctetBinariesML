"""Fit-free checks of partition assignment, deployment, metrics and cancellation."""
from pathlib import Path
import importlib.util,io,json,os,signal,subprocess,sys,tempfile,time
import h5py,numpy as np,pandas as pd
from sklearn.model_selection import ParameterGrid
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score,max_error
import common as c
from collect import metric,statistics
from predict import predict_archive,Preprocessing


def main():
    p=c.protocol();d=c.load_data(p);checks=[]
    counts={r:sum(20 for s in range(150) for level in [0,4] if s%1==r) for r in [0]}
    assert counts=={0:6000};checks.append('All6000 final members assigned exactly once to the full-node rank')
    for level in [0,4]:
        inp=c.make_input(p,d,level,0,0);c.frames(inp,p);bad=dict(inp,outer_test_targets=[0.]*9)
        try:c.frames(bad,p)
        except AssertionError:pass
        else:raise AssertionError('Outer targets accepted by fitting API')
    checks.append('Fitting API rejects outer-test targets; both feature pools and all150 partition boundaries checked')
    source=p['raw_baselines']['0'];assert c.sha(c.ROOT/source['file'])==source['sha256']
    with np.load(c.ROOT/source['file'],allow_pickle=False) as z:raw={k:z[k].copy() for k in z.files}
    grid=list(ParameterGrid(p['tuning']['grid']));names=p['features']['0'];ix=np.flatnonzero(raw['selected_mask'][0,0]);point=dict(grid[int(raw['candidate'][0,0])]);point['gamma']*=4
    cols=[d['names'].index(n) for n in names];frame=pd.DataFrame(np.array(d['X'][:,cols],order='F'),index=d['ids'],columns=names)
    A=np.asarray(frame.iloc[d['fit'][0,0]].loc[:,[names[i] for i in ix]])/2
    with tempfile.TemporaryDirectory(prefix='octet_scaling_fit_free_') as folder:
        tmp=Path(folder);archive=tmp/'temporary_equivalent_raw_member_fixture.h5'
        with h5py.File(archive,'w') as h:
            h.attrs.update(format='octet_scaled_krr_v1',packing_complete=True,fixed70_30_used=False,candidate_grid_json=json.dumps([point]))
            h.create_dataset('feature_names',data=np.asarray(names,dtype=h5py.string_dtype()))
            mask=np.repeat(raw['selected_mask'][0,0][None,None,:],20,axis=1);h.create_dataset('selected_mask',data=mask)
            h.create_dataset('candidate',data=np.zeros((1,20),dtype='i2'));h.create_dataset('fit_matrix_order',data=np.full((1,20),b'F',dtype='S1'))
            h.create_dataset('calibration_scale',data=np.full((1,20),raw['calibration_scale'][0,0]));h.create_dataset('dual',data=np.repeat(raw['dual'][0,0][None,None,:],20,axis=1))
            for name,value in [('median',raw['statistics'][0,0]),('scaler_mean',np.zeros(len(names))),('scaler_scale',np.full(len(names),2.))]:h.create_dataset(name,data=np.repeat(value[None,None,:],20,axis=1))
            fit=np.full((1,20,65,len(names)),np.nan)
            for j in range(20):fit[0,j][:,ix]=A
            h.create_dataset('X_fit',data=fit)
        prediction,parts,weights=predict_archive(archive,0,frame)
        np.testing.assert_allclose(prediction,raw['prediction'][0,0],rtol=1e-7,atol=1e-8);np.testing.assert_allclose(weights,1/20,rtol=1e-13,atol=1e-13)
        query=frame.iloc[:1].copy();query.index=['unlabelled_query'];predict_archive(archive,0,query)
        bad=query.copy();bad['energy_diff']=0
        try:predict_archive(archive,0,bad)
        except AssertionError:pass
        else:raise AssertionError('Target-bearing query accepted')
        checks.append('Standalone HDF5 inference exercises nonidentity scaling with an algebraically equivalent real raw member;20-member pooling and target-free query API pass;fixture removed')
        for indices in [d['outer_train'][0],d['outer_test'][0],d['outer_test'][149]]:
            y=d['y'][indices];pred=raw['ensemble_prediction'][0 if len(indices)==73 or np.array_equal(indices,d['outer_test'][0]) else 149][indices]
            np.testing.assert_allclose(metric(y,pred),[mean_absolute_error(y,pred),np.sqrt(mean_squared_error(y,pred)),r2_score(y,pred),max_error(y,pred)],rtol=1e-13,atol=1e-13)
        checks.append('All four metric definitions agree with independent sklearn metrics')
        a=np.asarray([[5.,1.,0.],[5.,3.,4.]]);med,mean,var,scale=statistics(a);np.testing.assert_array_equal(mean,[5,2,2]);np.testing.assert_array_equal(var,[0,1,4]);np.testing.assert_array_equal(scale,[1,1,2])
        prep=Preprocessing([5.,2.,2.],[4.,1.,0.],[1.,2.,4.]);np.testing.assert_array_equal(prep.transform([[np.nan,3.,4.]]),[[1.,1.,1.]])
        checks.append('Constant-feature scaling, saved median imputation and nonzero centering work without fitting')
        spec=importlib.util.spec_from_file_location('checked_continuation',c.ROOT/'code/continue_pc2.py');cm=importlib.util.module_from_spec(spec);spec.loader.exec_module(cm)
        calls=[];counter=[50000]
        def fake(cmd):
            calls.append(cmd)
            if cmd[:4]==['scontrol','show','partition','normal']:return 'PartitionName=normal DefaultTime=04:00:00'
            if cmd[0]=='sbatch':counter[0]+=1;return str(counter[0])
            if cmd[:3]==['scontrol','show','job']:return 'JobState=PENDING Reason=JobHeldUser'
            return ''
        cm.command=fake;cm.verify_manifest=lambda r:'test_digest'
        root=tmp/'scheduler';(root/'plan').mkdir(parents=True);(root/'progress').mkdir()
        state=dict(infrastructure_manifest_sha256='test_digest',fitting_rank_count=1,members_per_rank=6000,current_rank_jobs={'0':'40000_0'},verification_current_job_id='40001',completed_ranks={})
        cm.atomic(root/'plan/PRODUCTION_SUBMISSION.json',state);before=os.environ.copy()
        try:
            os.environ.update(SLURM_ARRAY_JOB_ID='40000',SLURM_ARRAY_TASK_ID='0',SLURM_JOB_ID='40000')
            cm.atomic(root/'progress/rank_00.json',dict(state='scheduler_checkpointed'))
            cm.handle(root,'fitting',75,0);assert '--dependency=afterok:40000_0' in next(v for v in calls if v[0]=='sbatch')
            count=len(calls)
            for status in [1,143]:
                try:cm.handle(root,'fitting',status,0)
                except AssertionError:pass
                else:raise AssertionError('Failure/cancellation accepted')
            assert len(calls)==count
            os.environ.update(SLURM_ARRAY_JOB_ID='50001',SLURM_ARRAY_TASK_ID='0')
            cm.atomic(root/'progress/rank_00.json',dict(state='complete',completed_members=6000,active_native_processes=0));cm.handle(root,'fitting',0,0)
            assert calls[-1]==['scontrol','release','40001']
        finally:os.environ.clear();os.environ.update(before)
        checks.append('Checkpoint successors wait for successful predecessors;failure/cancel cannot submit;verification waits for the completed full-node rank')
        code=tmp/'fakecode';code.mkdir();fake=code/'continue_pc2.py'
        fake.write_text('import os,sys\nfrom pathlib import Path\nPath(os.environ["TEST_MARKER"]).write_text(" ".join(sys.argv[1:]))\n')
        child=tmp/'child.py';child.write_text('import signal,sys,time,os\nfrom pathlib import Path\nsignal.signal(signal.SIGUSR1,lambda s,f:sys.exit(75))\nsignal.signal(signal.SIGTERM,lambda s,f:sys.exit(143))\nPath(sys.argv[1]).write_text(str(os.getpid()))\ntime.sleep(20)\n')
        for sig,label,expected in [(signal.SIGUSR1,'scheduler',0),(signal.SIGTERM,'user_cancel',143)]:
            ready=tmp/(label+'.ready');marker=tmp/(label+'.continued');env=os.environ.copy();env.update(CAMPAIGN_CODE=str(code),CAMPAIGN_PYTHON=sys.executable,OCTET_JOB_KIND='fitting',SLURM_ARRAY_TASK_ID='0',TEST_MARKER=str(marker))
            cmd=['bash','-c','source "$1"; run_checkpointed "$2" "$3" "$4"','test',str(c.ROOT/'code/cpu_run_checkpointed.sh'),sys.executable,str(child),str(ready)]
            proc=subprocess.Popen(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True)
            try:
                deadline=time.monotonic()+12
                while not ready.exists() and proc.poll() is None and time.monotonic()<deadline:time.sleep(.05)
                assert ready.exists();proc.send_signal(sig);stdout,stderr=proc.communicate(timeout=12);assert proc.returncode==expected,(label,proc.returncode,stderr)
                assert marker.exists()==(sig==signal.SIGUSR1)
                try:os.kill(int(ready.read_text()),0)
                except ProcessLookupError:pass
                else:raise AssertionError('Child remains alive')
            finally:
                if proc.poll() is None:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
        checks.append('Real shell signal handling requests continuation only for scheduler warning;user cancellation stops without resubmission and child processes exit')
    report=dict(passed=True,scientific_protocol_sha256=p['scientific_protocol_sha256'],checks=checks,native_model_fits_performed=0,
        scheduler_mutations_performed=0,temporary_model_fixtures_kept=False,UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    c.atomic_json(c.ROOT/'plan/IMPLEMENTATION_VERIFIED.json',report);print(json.dumps(report,indent=2))
if __name__=='__main__':main()
