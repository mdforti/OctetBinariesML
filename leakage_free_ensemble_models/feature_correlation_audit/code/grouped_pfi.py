"""Joint PFI of training-defined correlation groups, using only saved fitted KRRs."""
from pathlib import Path
import argparse, concurrent.futures, gzip, io, json, os, sys, time, zipfile
import numpy as np
import pandas as pd
import h5py
from threadpoolctl import threadpool_limits
import audit

ROOT, REPO, SOURCE = audit.ROOT, audit.REPO, audit.SOURCE
MODELS = DIAG = None


def forbidden(*args, **kwargs):
    raise AssertionError('Model fitting, tuning, SFS and calibration are forbidden during grouped PFI')


def initialize():
    global MODELS, DIAG
    if MODELS is not None:return
    sys.path.insert(0, str(REPO/'leakage_free_ensemble_models/D1/code'))
    sys.path.insert(0, str(SOURCE/'code'))
    import rpi_models
    import analyze_saved_results
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.model_selection import GridSearchCV
    from mlxtend.feature_selection import SequentialFeatureSelector
    KernelRidge.fit = GridSearchCV.fit = SequentialFeatureSelector.fit = forbidden
    rpi_models.run.core.calibrate_member = forbidden
    MODELS, DIAG = rpi_models, analyze_saved_results


def one_case(task):
    record, archive_root = task
    initialize()
    start = time.monotonic()
    dataset,level,split = record['dataset'],record['level'],record['split']
    package = Path(archive_root)/'models'/dataset/'main'/f'level_{level:02d}.h5'
    spec,members,core = MODELS.load_krr(package,split)
    with h5py.File(package,'r') as h:
        names=h['feature_names'].asstr()[:].tolist();ids=h['compound_ids'].asstr()[:].tolist()
        ix=h['outer_test_index'][split];training=h['outer_train_index'][split]
        raw=h['raw_descriptors'][:]
        # Group definitions are frozen before reading these test targets.
        truth=h['reference_targets_eV_per_atom'][:][ix]
        saved_prediction=h['ensemble_prediction'][split][ix]
        calibration=h['calibration_scale'][split]
    np.testing.assert_array_equal([m['calibration_scale'] for m in members],calibration)
    query=pd.DataFrame(raw[ix],index=[ids[i] for i in ix],columns=names)
    assert spec['test_compounds']==query.index.tolist()
    assert sorted(f for group in record['groups'] for f in group['features'])==sorted(set().union(*(set(m['features']) for m in members)))
    _,spearman,_,_,_=audit.correlations(raw[training])
    for group in record['groups']:
        col=[names.index(f) for f in group['features']]
        if len(col)>1:assert np.min(abs(spearman[np.ix_(col,col)]))>=.9-1e-12
    with zipfile.ZipFile(SOURCE/dataset/'results/PFI_CACHE.zip') as z:
        with np.load(io.BytesIO(z.read(f'level_{level:02d}/split_{split:03d}.npz')),allow_pickle=False) as cached:
            permutations=cached['permutations'].copy();individual=cached['loss'].copy()
            feature_names=cached['features'].tolist();baseline=float(cached['baseline_mae'])
    rng=np.random.default_rng(20261105+split)
    np.testing.assert_array_equal(permutations,np.stack([rng.permutation(len(ix)) for _ in range(20)]))
    nontrivial=[g for g in record['groups'] if len(g['features'])>1]
    # A singleton control independently checks all twenty cached permutations.
    singleton=next((g for g in record['groups'] if len(g['features'])==1),None)
    evaluated=nontrivial+([singleton] if singleton is not None else [])
    n=len(ix);blocks=1+20*len(evaluated)
    pred=np.empty((blocks,n,20));risk=np.empty_like(pred)
    with threadpool_limits(1):
        for j,member in enumerate(members):
            frame=core.descriptor_frame(query,member['features'])
            a=np.asarray(member['model'][:-1].transform(frame),float)
            np.testing.assert_array_equal(a,frame.to_numpy())
            pieces=[a];affected=[]
            for k,group in enumerate(evaluated):
                columns=[member['features'].index(f) for f in group['features'] if f in member['features']]
                if not columns:continue
                b=np.broadcast_to(a,(20,*a.shape)).copy()
                b[:,:,columns]=a[permutations][:,:,columns]
                pieces.append(b.reshape(-1,a.shape[1]));affected.append(k)
            pp,rr=DIAG.fast_component(member,np.vstack(pieces))
            pp=pp.reshape(-1,n);rr=rr.reshape(-1,n)
            pred[:,:,j]=pp[0];risk[:,:,j]=rr[0]
            for source,k in enumerate(affected):
                pred[1+20*k:1+20*(k+1),:,j]=pp[1+20*source:1+20*(source+1)]
                risk[1+20*k:1+20*(k+1),:,j]=rr[1+20*source:1+20*(source+1)]
        prediction,weights=core.combine(pred.reshape(-1,20),risk.reshape(-1,20))
        prediction=prediction.reshape(blocks,n)
        np.testing.assert_allclose(prediction[0],saved_prediction,rtol=1e-9,atol=1e-7)
        np.testing.assert_allclose(np.abs(prediction[0]-truth).mean(),baseline,rtol=1e-8,atol=1e-7)
        np.testing.assert_allclose(weights.sum(axis=1),1,rtol=1e-12,atol=1e-12)
        loss=(abs(prediction[1:]-truth).mean(axis=1)-abs(prediction[0]-truth).mean()).reshape(-1,20)
        assert np.isfinite(loss).all()
        singleton_error=0.
        if singleton is not None:
            original=individual[feature_names.index(singleton['features'][0])]
            np.testing.assert_allclose(loss[-1],original,rtol=1e-8,atol=1e-7)
            singleton_error=float(np.max(abs(loss[-1]-original)))
        native_error=0.;weight_error=0.;checks=0
        if split==0:
            for k in sorted(set([0,len(nontrivial)//2,len(nontrivial)-1])) if nontrivial else []:
                b=query.copy();features=nontrivial[k]['features']
                b.loc[:,features]=b.loc[:,features].to_numpy()[permutations[0]]
                native=core.predict_runtime(members,b)
                block=1+20*k
                np.testing.assert_allclose(prediction[block],native[0],rtol=1e-9,atol=1e-7)
                actual_weights=weights.reshape(blocks,n,20)[block]
                np.testing.assert_allclose(actual_weights,native[2],rtol=1e-8,atol=1e-7)
                native_error=max(native_error,float(np.max(abs(prediction[block]-native[0]))))
                weight_error=max(weight_error,float(np.max(abs(actual_weights-native[2]))));checks+=1
    rows=[]
    for k,group in enumerate(nontrivial):
        marginal=individual[[feature_names.index(f) for f in group['features']]]
        rows.append(dict(dataset=dataset,level=level,split=split,group_id=group['group_id'],
                         features=json.dumps(group['features']),n_features=len(group['features']),
                         group_PFI=float(loss[k].mean()),sum_individual_PFI=float(marginal.mean(axis=1).sum()),
                         largest_individual_PFI=float(marginal.mean(axis=1).max()),
                         group_minus_individual_sum=float(loss[k].mean()-marginal.mean(axis=1).sum()),
                         permutation_losses=json.dumps(loss[k].tolist()),
                         sum_individual_permutation_losses=json.dumps(marginal.sum(axis=0).tolist())))
    receipt=dict(dataset=dataset,level=level,split=split,groups=len(rows),
                 baseline_max_difference=float(np.max(abs(prediction[0]-saved_prediction))),
                 singleton_max_difference=singleton_error,native_max_difference=native_error,
                 native_weight_max_difference=weight_error,native_group_checks=checks,
                 elapsed_seconds=time.monotonic()-start)
    return rows,receipt


def aggregate(frame):
    rows=[]
    for (dataset,level,group),g in frame.groupby(['dataset','level','group_id'],sort=True):
        assert g.split.nunique()==len(g)
        assert g.features.nunique()==g.n_features.nunique()==1
        rows.append(dict(dataset=dataset,level=int(level),group_id=group,features=g.features.iloc[0],
                         n_features=int(g.n_features.iloc[0]),splits_present=len(g),fraction_of_150=len(g)/150,
                         mean_group_PFI=float(g.group_PFI.mean()),group_PFI_split_SD=float(g.group_PFI.std(ddof=0)),
                         median_group_PFI=float(g.group_PFI.median()),mean_sum_individual_PFI=float(g.sum_individual_PFI.mean()),
                         mean_largest_individual_PFI=float(g.largest_individual_PFI.mean()),
                         mean_group_minus_individual_sum=float(g.group_minus_individual_sum.mean())))
    return pd.DataFrame(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive-root',type=Path,default=Path('/home/storage/kumarrn7/octet_binaries_ml/cuag_d_corrected_20261117'))
    parser.add_argument('--workers',type=int,default=4)
    a=parser.parse_args();out=ROOT/'analysis'
    assert 1<=a.workers<=4
    audit_receipt=json.loads((out/'AUDIT_VERIFIED.json').read_text());assert audit_receipt['passed']
    definition=out/'GROUP_DEFINITIONS.jsonl.gz'
    with gzip.open(definition,'rt') as stream:records=[json.loads(line) for line in stream]
    assert len(records)==2700 and len({(r['dataset'],r['level'],r['split']) for r in records})==2700
    tasks=[(r,str(a.archive_root)) for r in records]
    audit.dump(out/'GROUP_PFI_CONFIGURATION.json',dict(method='jointly permute each complete-linkage training group',
        group_definitions_sha256=audit.sha(definition),audit_receipt_sha256=audit.sha(out/'AUDIT_VERIFIED.json'),
        source_sha256=audit.sha(Path(__file__)),feature_groups_frozen_before_test_targets=True,
        levels=list(range(9)),datasets=['D1','D2'],outer_splits=150,permutations=20,seed='20261105 + split',
        weights_recomputed=True,calibration_frozen=True,new_fits=0,new_SFS=0,
        scope='All non-singleton training-defined groups; exact group memberships and occurrence counts retained',workers=a.workers))
    done=[];first=True;all_rows=[]
    with gzip.open(out/'GROUP_PFI_PER_SPLIT.csv.gz','wt',newline='') as stream:
        # Gate both datasets and the detailed paper cases before dispatching all cases.
        pilots=[next(t for t in tasks if (t[0]['dataset'],t[0]['level'],t[0]['split'])==key) for key in [('D1',0,0),('D1',4,0),('D2',6,0)]]
        completed=set()
        for task in pilots:
            rows,receipt=one_case(task);done.append(receipt);all_rows.extend(rows)
            pd.DataFrame(rows).to_csv(stream,index=False,header=first);first=False
            completed.add((receipt['dataset'],receipt['level'],receipt['split']))
            print(json.dumps(dict(phase='native_gate',**receipt)),flush=True)
        remaining=[t for t in tasks if (t[0]['dataset'],t[0]['level'],t[0]['split']) not in completed]
        with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as pool:
            for rows,receipt in pool.map(one_case,remaining,chunksize=1):
                done.append(receipt);all_rows.extend(rows)
                pd.DataFrame(rows).to_csv(stream,index=False,header=first);first=False
                if len(done)%150==0:print(json.dumps(dict(completed_cases=len(done),last=receipt)),flush=True)
    frame=pd.DataFrame(all_rows)
    aggregate(frame).to_csv(out/'GROUP_PFI_EXACT_MEMBERSHIP_SUMMARY.csv',index=False)
    pd.DataFrame(done).to_csv(out/'GROUP_PFI_CASE_VERIFICATION.csv',index=False)
    assert len(done)==2700
    audit.dump(out/'GROUP_PFI_VERIFIED.json',dict(passed=True,ensemble_cases=2700,non_singleton_group_cases=len(frame),
         native_group_checks=sum(r['native_group_checks'] for r in done),
         maximum_native_prediction_difference=max(r['native_max_difference'] for r in done),
         maximum_native_weight_difference=max(r['native_weight_max_difference'] for r in done),
         maximum_cached_singleton_difference=max(r['singleton_max_difference'] for r in done),
         all_baselines_and_normalized_weights_checked=True,all_training_group_thresholds_checked=True,
         source_sha256=audit.sha(Path(__file__)),definition_sha256=audit.sha(definition),
         new_fits=0,new_SFS=0,calibration_refits=0,workers_exited=True,all_finite_outcomes_retained=True))


if __name__=='__main__':main()
