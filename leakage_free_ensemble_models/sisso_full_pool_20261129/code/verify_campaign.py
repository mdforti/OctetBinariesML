"""Guard, checkpoint, deployment and cancellation checks, using a real pilot fit.

No native search or scientific fit is run by this verification. All artificial
ensemble/checkpoint fixtures are private temporary test files and are removed.
"""
from pathlib import Path
import argparse,collections,copy,gzip,hashlib,json,os,signal,subprocess,sys,tempfile,time
import h5py,numpy as np,pandas as pd
import full_pool_worker as w
import query_precision as qp
import collect_full_pool as collect
from predict_full_pool import predict_archive

ROOT=Path(__file__).resolve().parents[1]

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--fixture',required=True);a=parser.parse_args()
    p,data=w.load_protocol();units=json.loads((ROOT/'inputs/FEATURE_UNITS.json').read_text())
    checks=[]
    counts=collections.Counter()
    for ds in ['D1','D2']:
        for level in range(9):
            for split in range(150):counts[w.owner(ds,level,split,10)]+=20
    assert set(counts)==set(range(10)) and set(counts.values())=={5400} and sum(counts.values())==54000
    checks.append('All54,000members assigned exactly once,5,400perrank')
    for ds in ['D1','D2']:
        for level in [0,4,8]:
            expected=json.loads((ROOT/'pilot_inputs'/f'full_{ds}_L{level:02d}_s000_m00.json').read_text())
            actual=w.make_input(ds,level,0,0,p=p,data=data,units=units)
            assert actual==expected,(ds,level)
    checks.append('Production input generation exactly matches all6 full-pool pilot inputs,including units/partitions/signatures')
    result=json.loads(Path(a.fixture).read_text())
    pilot=json.loads((ROOT/'pilot_results/PILOT_PASSED.json').read_text())
    record=next(v for v in pilot['records'] if v['name']=='full_D1_L00_s000_m00')
    assert hashlib.sha256(Path(a.fixture).read_bytes()).hexdigest()==record['result_sha256']
    inp=w.make_input('D1',0,0,0,p=p,data=data,units=units);w.validate_result(result,inp)
    features=inp['features'];frame=pd.DataFrame(np.asarray(inp['query_descriptors']),index=inp['compound_ids'],columns=features)
    ys=pd.Series(data['D1']['y'],index=inp['compound_ids'])
    for dim in ['2','3']:
        q=result['dimensions'][dim];model=q['model']
        recal=qp.calibrate(model,frame.loc[model['fit_compounds']],frame.loc[model['validation_compounds']],ys.loc[model['validation_compounds']])
        np.testing.assert_allclose(recal['calibration_scale'],q['calibration']['calibration_scale'],rtol=1e-8,atol=1e-10)
        pred,basis=qp.model_values(model,frame);np.testing.assert_allclose(pred,q['prediction'],rtol=1e-9,atol=1e-8)
    checks.append('Both dimensional pilot models replay and validation scales independently recompute')
    for change in ['feature_pool','validation_labels','member_identity']:
        wrong=copy.deepcopy(inp)
        if change=='feature_pool':wrong['features']=wrong['features'][:-1]
        elif change=='validation_labels':wrong['validation_targets'][0]+=1;wrong.pop('input_signature');wrong['input_signature']=hashlib.sha256(w.canonical(wrong)).hexdigest()
        else:wrong['member']=1
        try:w.validate_result(result,wrong)
        except AssertionError:pass
        else:raise AssertionError('Wrong input accepted:'+change)
    checks.append('Changed feature pool,validation labels or member identity are rejected')
    with tempfile.TemporaryDirectory(prefix='octet_fullpool_verify_') as folder:
        tmp=Path(folder);oldroot=w.ROOT
        try:
            w.ROOT=tmp;w.P=p;w.STORES.clear();w.COMPLETED=0
            w.save_member(('D1',0,0,0),result)
            path=w.checkpoint_path(w.key_for('D1',0,0))
            valid=path.read_bytes();w.STORES.clear();_,saved=w.get_store('D1',0,0)
            assert list(saved['members'])==['0'] and not saved['complete']
            w.validate_result(saved['members']['0'],inp)
            try:w.save_member(('D1',0,0,0),result)
            except AssertionError:pass
            else:raise AssertionError('Duplicate member overwritten')
            invalid=copy.deepcopy(saved);invalid['protocol_sha256']='wrong'
            with gzip.open(path,'wt') as stream:json.dump(invalid,stream)
            w.STORES.clear()
            try:w.get_store('D1',0,0)
            except AssertionError:pass
            else:raise AssertionError('Different scientific protocol accepted')
            path.write_bytes(valid)
        finally:w.ROOT=oldroot;w.STORES.clear()
        checks.append('Partial checkpoint resumes;duplicate members and mismatched protocols are rejected')
        # API fixture duplicates a real fitted member, solely to test 20-member packaging.
        archive=tmp/'synthetic_test_fixture.h5'
        with h5py.File(archive,'w') as h:
            h.attrs.update(format='octet_full_pool_sisso_v1',packing_complete=True,SFS_used=False,KRR_fit_used=False,fixed70_30_used=False)
            for dim in ['2','3']:
                q=result['dimensions'][dim];group=h.create_group(dim+'D')
                value=json.dumps({'model':q['model'],'calibration':q['calibration']},sort_keys=True)
                collect.put_blob(group,'model',[value]*20)
        for dim in [2,3]:
            pred,components,weights=predict_archive(archive,dim,0,frame)
            np.testing.assert_allclose(pred,result['dimensions'][str(dim)]['prediction'],rtol=1e-12,atol=1e-12)
            np.testing.assert_allclose(weights,np.full(weights.shape,1/20),rtol=1e-12,atol=1e-12)
            query=frame.iloc[:1].copy();query.index=['new_unlabelled_query']
            pred,_,_=predict_archive(archive,dim,0,query);assert np.isfinite(pred).all()
        checks.append('Standalone HDF5 descriptor-only inference and normalized 20-member pooling work;test fixtures removed')
        from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score,max_error
        pred=np.asarray(result['dimensions']['3']['prediction'])
        for ix in [data['D1']['outer_train'][0],data['D1']['outer_test'][0]]:
            truth=data['D1']['y'][ix];calculated=collect.metric(truth,pred[ix])
            independent=[mean_absolute_error(truth,pred[ix]),np.sqrt(mean_squared_error(truth,pred[ix])),r2_score(truth,pred[ix]),max_error(truth,pred[ix])]
            np.testing.assert_allclose(calculated,independent,rtol=1e-13,atol=1e-13)
        checks.append('All4 metric definitions agree with independent sklearn functions')
        fakebin=tmp/'fakebin';fakebin.mkdir()
        fake=fakebin/'continue_pc2.py';fake.write_text('import os,sys\nfrom pathlib import Path\nPath(os.environ["TEST_CONTINUATION_MARKER"]).write_text(" ".join(sys.argv[1:]))\n')
        child=tmp/'child.py';child.write_text('import signal,sys,time,os\nfrom pathlib import Path\nsignal.signal(signal.SIGUSR1,lambda s,f:sys.exit(75))\nsignal.signal(signal.SIGTERM,lambda s,f:sys.exit(143))\nPath(sys.argv[1]).write_text(str(os.getpid()))\ntime.sleep(20)\n')
        for sig,label,expected in [(signal.SIGUSR1,'scheduler',0),(signal.SIGTERM,'user_cancel',143)]:
            ready=tmp/(label+'.ready');marker=tmp/(label+'.requeue')
            env=os.environ.copy();env.update(SISSO_CODE=str(fakebin),SISSO_PYTHON=sys.executable,OCTET_JOB_KIND='fitting',TEST_CONTINUATION_MARKER=str(marker),SLURM_JOB_ID='12345',SLURM_ARRAY_JOB_ID='12345',SLURM_ARRAY_TASK_ID='0')
            command=['bash','-c','source "$1"; run_checkpointed "$2" "$3" "$4"','test',str(ROOT/'code/cpu_run_checkpointed.sh'),sys.executable,str(child),str(ready)]
            process=subprocess.Popen(command,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True)
            try:
                deadline=time.monotonic()+12
                while not ready.exists() and process.poll() is None and time.monotonic()<deadline:time.sleep(.05)
                assert ready.exists(),'Fixture failed to start'
                process.send_signal(sig);out,err=process.communicate(timeout=12)
                assert process.returncode==expected,(label,process.returncode,err.decode())
                assert marker.exists()==(sig==signal.SIGUSR1)
                if marker.exists():assert marker.read_text()=='--kind fitting --exit-code 75 --rank 0'
                pid=int(ready.read_text())
                try:os.kill(pid,0)
                except ProcessLookupError:pass
                else:raise AssertionError('Child process remains alive')
            finally:
                if process.poll() is None:os.killpg(process.pid,signal.SIGKILL);process.wait()
        checks.append('Scheduler warning requests a dependent successor;user cancellation never submits;both child processes exit')
    report=dict(passed=True,scientific_protocol_sha256=p['scientific_protocol_sha256'],checks=checks,
        native_searches_performed=0,scientific_model_fits_performed=0,artificial_fixtures_kept=False,
        real_pilot_fixture_sha256=record['result_sha256'],UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    w.atomic_json(ROOT/'plan/IMPLEMENTATION_VERIFIED.json',report);print(json.dumps(report,indent=2))

if __name__=='__main__':main()
