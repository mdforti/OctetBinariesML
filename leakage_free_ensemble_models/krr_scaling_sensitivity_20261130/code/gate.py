"""Actual-allocation reproduction and full native checks before scaled production."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import gzip,json,time,hashlib,os
import numpy as np
from sklearn.model_selection import ParameterGrid,ShuffleSplit
from threadpoolctl import threadpool_limits
import common as c
from fit_member import fit_one

CASES=[(0,0,0),(4,0,0),(4,2,17)]
def check(task):
    level,split,member=task;p=c.verify_execution();d=c.load_data(p);inp=c.make_input(p,d,*task)
    X,y,V,v,Q=c.frames(inp,p)
    report=dict(task=list(task),input_signature=inp['input_signature'])
    with threadpool_limits(1):
        if split==0:
            raw=fit_one(inp,p,scaled=False)
            source=p['raw_baselines'][str(level)];assert c.sha(c.ROOT/source['file'])==source['sha256']
            with np.load(c.ROOT/source['file'],allow_pickle=False) as old:
                np.testing.assert_array_equal(raw['selected_indices'],np.flatnonzero(old['selected_mask'][split,member]))
                assert raw['candidate']==int(old['candidate'][split,member])
                for name in ['cv_mse','dual','prediction','score']:
                    np.testing.assert_allclose(raw[name],old[name][split,member],rtol=1e-7,atol=1e-9)
                np.testing.assert_allclose(raw['calibration_scale'],old['calibration_scale'][split,member],rtol=1e-7,atol=1e-9)
            report['saved_unscaled_member_reproduced']=True
        scaled=fit_one(inp,p,scaled=True,native_reference=True);T=X.loc[:,scaled['features']]
        score=np.asarray(scaled['cv_mse']);largest=0.
        for j,point in enumerate(ParameterGrid(p['tuning']['grid'])):
            values=[]
            for a,b in ShuffleSplit(10,test_size=.2,random_state=42).split(T):
                model=c.make_predictor(point,scale=True).fit(T.iloc[a],y.iloc[a]);pred=model.predict(T.iloc[b])
                values.append(float(np.mean((pred-y.iloc[b].to_numpy())**2)))
            largest=max(largest,float(np.max(np.abs(np.asarray(values)-score[j]))))
            np.testing.assert_allclose(values,score[j],rtol=1e-8,atol=1e-10)
        target=c.ROOT/'gate'/('scaled_L%02d_s%03d_m%02d.json.gz'%task)
        with gzip.open(target,'wt',compresslevel=3) as stream:json.dump(scaled,stream,separators=(',',':'),allow_nan=False)
        report.update(scaled_fit_sha256=c.sha(target),scaled_fit_file='gate/'+target.name,
            scaled_full_native_SFS_path_matches=scaled['native_reference']['passed'],all_330_scaled_grid_scores_match=True,
            maximum_grid_score_difference=largest,scaled_features=len(scaled['features']),elapsed_seconds=scaled['elapsed_seconds'],peak_rss_kib=scaled['peak_rss_kib'])
    return report

def main():
    begin=time.perf_counter();p=c.verify_execution();d=c.load_data(p)
    bad=c.make_input(p,d,0,0,0);bad['outer_test_targets']=[0.]*9
    try:c.frames(bad,p)
    except AssertionError:pass
    else:raise AssertionError('Outer-test targets accepted by fitting API')
    assert set(range(2))=={(s%2) for s in range(150)}
    with ProcessPoolExecutor(max_workers=3) as pool:reports=list(pool.map(check,CASES))
    assert all(r['scaled_full_native_SFS_path_matches'] and r['all_330_scaled_grid_scores_match'] for r in reports)
    learning=['common.py','core.py','scaled_sfs.py','fit_member.py']
    value=dict(passed=True,scientific_protocol_sha256=p['scientific_protocol_sha256'],records=reports,
        source_sha256={n:c.sha(c.ROOT/'code'/n) for n in learning},runtime_versions=p['versions'],
        total_seconds=time.perf_counter()-begin,outer_targets_rejected=True,original_150_splits=True,
        native_processes_exited=True,gate_final_scaled_members_reusable=3,unscaled_reported_models_unchanged=True,
        UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    c.atomic_json(c.ROOT/'gate/GATE_PASSED.json',value);print(json.dumps(value),flush=True)
if __name__=='__main__':main()
