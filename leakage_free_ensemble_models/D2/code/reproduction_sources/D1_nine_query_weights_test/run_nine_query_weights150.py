"""D1 AtomF/Rec1..8:the frozen Rec4 query-precision rule on all150 splits.

Only ensemble weights change. All27000 native source KRRs,SFS65 lists,original
level-specific settings,and65/8 and73/9 partitions are retained. No new fits.
"""
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import argparse,gzip,hashlib,json,multiprocessing as mp,os,sys,time,traceback
sys.dont_write_bytecode=True
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
REPO=Path('/home/users/kumarrn7/2025_octetbinaryiesml')
sys.path.insert(0,str(REPO/'D1_weight_and_scorer_diagnosis_20261104'))
import run_query_variance_control150 as v
import joblib,numpy as np,pandas as pd
from scipy.linalg import cholesky,cho_solve
from sklearn.linear_model._ridge import _solve_cholesky_kernel
from sklearn.kernel_ridge import KernelRidge
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import ShuffleSplit
from threadpoolctl import threadpool_limits
b=v.s.b;BASE=v.s.BASE
OUT=Path('/home/storage/kumarrn7/octet_binaries_ml/d1_nine_query_weights150_20261104')
METHOD=v.METHOD;EPS=v.EPS
X=Y=MANIFEST=BASE_MANIFEST=None
WORKERS=6


def sha(path):return b.sha(Path(path))
def read(path):return b.read(Path(path))
def write(path,value):return b.write(Path(path),value)


def packed(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+f'.tmp.{os.getpid()}')
    temporary.write_bytes(gzip.compress(json.dumps(value,allow_nan=False).encode(),mtime=0));temporary.replace(path)


def sources():
    files=[Path(__file__),Path(v.__file__),Path(b.__file__),BASE/'ALL_1350_VERIFIED.json',BASE/'run_manifest.json',
        BASE/'COMPLETED_LEVELS_ALL_METRICS.csv',BASE/'ORIGINAL_SAVED_VS_SFS65_ALL_NINE.csv',BASE/'per_split_metrics.csv',
        v.OUT/'RESULTS_READY.json',v.OUT/'INDEPENDENT_ALL150_AUDIT.json']
    files.extend(REPO/'KRR_ensamble_ML_model/krr_with_82_datapoints_ensemble'/('ensemble_cv_metrics_rec_none.csv' if level==0 else f'ensemble_cv_metrics_ab{level}.csv') for level in range(9))
    return {str(p):sha(p) for p in files}


def init():
    global X,Y,MANIFEST,BASE_MANIFEST
    b.host();BASE_MANIFEST=b.verify_runtime(BASE)
    X,Y,meta=b.load_dataset(REPO,'D1');assert len(X)==82 and not meta['excluded_compounds']
    assert b.fingerprint(X,Y)==BASE_MANIFEST['protocol']['full_data_sha256']
    MANIFEST=read(OUT/'run_manifest.json');assert sources()==MANIFEST['source_sha256']
    assert MANIFEST['source_protocol_sha256']==BASE_MANIFEST['protocol_sha256']


def paths(level,n):return BASE/f'level_{level:02d}/split_{n:03d}',OUT/f'level_{level:02d}/split_{n:03d}'


def no_fitting():
    guard=ExitStack()
    for cls in [KernelRidge,StandardScaler,SimpleImputer,v.r.fs.SequentialFeatureSelector]:
        guard.enter_context(patch.object(cls,'fit',side_effect=AssertionError('This campaign allows no fitting or SFS')))
    return guard


def member_audit(level,n,j,item,model):
    part=BASE_MANIFEST['protocol']['partitions'][n];train=part['training_compounds'];test=part['test_compounds']
    a,c=list(ShuffleSplit(20,test_size=.1,random_state=42).split(np.arange(73)))[j]
    fit=[train[i] for i in a];own=[train[i] for i in c]
    folder=Path(item['model_path']).parent;marker=read(folder/'fit_complete.json');audit=read(folder/'training_audit.json')
    assert marker['signature']['protocol_sha256']==BASE_MANIFEST['protocol_sha256']
    assert marker['signature']['level']==level and marker['signature']['outer_split']==n and marker['signature']['member']==j
    for name in ['training_audit.json','SELECTION_REFERENCE.json']:
        assert sha(folder/name)==marker['artifact_sha256'][name]
    assert marker['artifact_sha256']['model.joblib']==item['model_sha256']
    assert audit['fit_compounds']==audit['SFS_fit_compounds']==fit and audit['member_validation_compounds']==own
    assert len(fit)==65 and len(own)==8 and set(fit+own)==set(train) and not set(fit+own)&set(test)
    assert audit['SFS_fit_rows']==65 and audit['SFS_feature_lists_per_member']==1 and audit['SFS_before_parameter_tuning']
    assert audit['features_held_fixed_for_all_tuning_folds_and_candidates'] and not audit['SFS_refitted_inside_parameter_CV']
    assert not audit['member_validation_targets_passed_to_fitter'] and not audit['outer_test_passed_to_fitter']
    names=item['features'];assert names==audit['features'];allowed=b.feature_names_for_level(X.columns,level)
    assert len(allowed)==24+12*level and set(names)<=set(allowed)
    assert b.fingerprint(X.loc[fit,allowed],Y.loc[fit])==marker['signature']['training_data_sha256']
    assert b.descriptor_hash(X.loc[own,allowed])==marker['signature']['validation_descriptors_sha256']
    krr=model.named_steps['krr'];params=audit['best_params'];points=BASE_MANIFEST['protocol']['candidate_grids'][str(level)]
    assert params==points[audit['best_candidate_index']] and all(krr.get_params()[key]==value for key,value in params.items())
    assert model.named_steps['scale']=='passthrough'
    T=X.loc[fit,names];A=model[:-1].transform(T)
    np.testing.assert_array_equal(A,krr.X_fit_)
    np.testing.assert_allclose(model.named_steps['imputer'].statistics_,np.median(T.to_numpy(),axis=0),rtol=1e-12,atol=1e-13)
    return fit,own,audit,dict(model_sha256=item['model_sha256'],training_audit_sha256=marker['artifact_sha256']['training_audit.json'],selection_reference_sha256=marker['artifact_sha256']['SELECTION_REFERENCE.json'])


def factor(krr):
    K=krr._get_kernel(krr.X_fit_)
    return cholesky(K+float(krr.alpha)*np.eye(65),lower=True)


def freeze(task):
    level,n=task;source,folder=paths(level,n);path=source/'ENSEMBLE_FROZEN.json';before=sha(path);original=read(path)
    assert original['recursion_order']==level and original['training_compounds']==BASE_MANIFEST['protocol']['partitions'][n]['training_compounds']
    assert not original['weight_learning']['fixed_70_30_error_mix_used'];bundle=b.load_reference_ensemble(path)
    saved=pd.read_csv(source/'MEMBER_VALIDATION_predictions.csv',index_col=0)
    assert saved.shape==(73,20) and np.array_equal(np.isfinite(saved.to_numpy()).sum(axis=0),np.full(20,8))
    records=[]
    with threadpool_limits(1),no_fitting():
        for j,(item,member) in enumerate(zip(original['members'],bundle['members'])):
            model=member['model'];fit,own,audit,digests=member_audit(level,n,j,item,model);names=item['features'];krr=model.named_steps['krr'];L=factor(krr)
            # Replay sklearn's original positive-definite solve. A different
            # lower-triangular solve can round differently for large raw kernels.
            K=krr._get_kernel(krr.X_fit_)
            dual=_solve_cholesky_kernel(K.copy(),Y.loc[fit].to_numpy()[:,None],np.array([float(krr.alpha)]),copy=False).ravel()
            np.testing.assert_allclose(dual,krr.dual_coef_,rtol=1e-12,atol=1e-12)
            ownX=X.loc[own,names];B=model[:-1].transform(ownX);variance,*_=v.positive_variance(krr,L,B)
            pred=model.predict(ownX);np.testing.assert_allclose(pred,saved.loc[own].iloc[:,j],rtol=1e-9,atol=1e-10)
            error2=(pred-Y.loc[own].to_numpy())**2;scale=float(np.mean((error2+EPS)/variance));assert np.isfinite(scale) and scale>0
            records.append(dict(member=j,features=names,fit_compounds=fit,own_validation_compounds=own,params=audit['best_params'],
                model_path=item['model_path'],**digests,calibration_scale=scale,own_kernel_variance=variance.tolist(),own_predictions=pred.tolist(),own_squared_errors=error2.tolist(),source_weight=float(member['weight'])))
    assert sha(path)==before
    if level==4:
        old=read(v.OUT/f'current_raw_SFS65/split_{n:03d}/ENSEMBLE_FROZEN.json')
        for new,reference in zip(records,old['members']):
            assert new['features']==reference['features'] and new['fit_compounds']==reference['fit_compounds'] and new['own_validation_compounds']==reference['own_validation_compounds']
            for field in ['calibration_scale','own_kernel_variance','own_predictions','own_squared_errors']:
                np.testing.assert_allclose(new[field],reference[field],rtol=1e-11,atol=1e-12)
    write(folder/'ENSEMBLE_FROZEN.json',dict(kind='D1_nine_query_precision',method=METHOD,dataset='D1',level=level,split=n,training_compounds=original['training_compounds'],
        source_ensemble=str(path),source_sha256=before,members=records,EPS_eV_squared=EPS,fixed70_30_used=False,new_KRR_fits=0,new_SFS_searches=0,
        formula=MANIFEST['formula'],UTC=b.now()))
    return task


def predict_frozen(path,query):
    """Descriptor-only;recompute kernel factors from saved matrices,no fitting."""
    if any(k in query.columns for k in ['energy_diff','reference_eV','target','y']):raise ValueError('Descriptors only')
    if not query.index.is_unique:raise ValueError('Unique compound identifiers required')
    spec=read(path);assert spec['method']==METHOD and not spec['fixed70_30_used'] and spec['EPS_eV_squared']==EPS
    assert sha(spec['source_ensemble'])==spec['source_sha256']
    bundle=b.load_reference_ensemble(Path(spec['source_ensemble']));predictions=[];risks=[]
    for d,m in zip(spec['members'],bundle['members']):
        assert d['member']==m['member'] and d['features']==m['features'] and sha(d['model_path'])==d['model_sha256']
        model=m['model'];krr=model.named_steps['krr'];F=query.loc[:,d['features']].astype(float).replace([np.inf,-np.inf],np.nan)
        B=model[:-1].transform(F);value,*_=v.positive_variance(krr,factor(krr),B)
        predictions.append(model.predict(F));risks.append(d['calibration_scale']*value)
    components=np.array(predictions).T;risk=np.array(risks).T;weights=1/risk;weights/=weights.sum(axis=1,keepdims=True)
    assert np.isfinite(weights).all() and (weights>0).all();np.testing.assert_allclose(weights.sum(axis=1),1,rtol=1e-12,atol=1e-12)
    pred=np.sum(components*weights,axis=1)
    np.testing.assert_allclose(pred,[sum(float(x)*float(w) for x,w in zip(row,ww)) for row,ww in zip(components,weights)],rtol=1e-12,atol=1e-12)
    return pred,components,weights,risk


def scalar_metrics(truth,pred):
    import math
    residual=[float(a)-float(c) for a,c in zip(truth,pred)];n=len(residual);sq=math.fsum(z*z for z in residual);mean=math.fsum(float(z) for z in truth)/n
    return dict(MAE=math.fsum(abs(z) for z in residual)/n,RMSE=math.sqrt(sq/n),R2=1-sq/math.fsum((float(z)-mean)**2 for z in truth),MaxAE=max(abs(z) for z in residual))


def assess(task):
    assert (OUT/'ALL1350_RULES_FROZEN.json').exists();level,n=task;source,folder=paths(level,n);path=folder/'ENSEMBLE_FROZEN.json';before=sha(path)
    part=BASE_MANIFEST['protocol']['partitions'][n];ids=part['training_compounds']+part['test_compounds'];rows=[]
    with threadpool_limits(1),no_fitting():
        prediction,components,weights,risk=predict_frozen(path,X.loc[ids])
        for partition,selection in [('train',slice(0,73)),('test',slice(73,82))]:
            cases=ids[selection];actual=prediction[selection];truth=Y.loc[cases].to_numpy();frame=pd.DataFrame(dict(reference_eV=truth,prediction_eV=actual),index=cases)
            scalar=scalar_metrics(truth,actual);native=b.calculate_metrics(truth,actual)
            for key in scalar:np.testing.assert_allclose(scalar[key],native[key],rtol=1e-10,atol=1e-11)
            frame.to_csv(folder/(partition+'_predictions.csv'),index_label='compound')
            rows.append(dict(level=level,split=n,partition=partition,method=METHOD,**scalar))
        with (folder/'DETAILS.npz').open('wb') as handle:np.savez_compressed(handle,components=components,weights=weights,calibrated_variance=risk)
        # Exact same native predictions must reproduce the old corrected ensemble.
        original=read(source/'ENSEMBLE_FROZEN.json');oldpred=components@np.array([d['weight'] for d in original['members']])
        for name,selection in [('Train',slice(0,73)),('Test',slice(73,82))]:
            saved=pd.read_csv(source/(name+'_predictions.csv'),index_col=0).loc[ids[selection]]
            np.testing.assert_allclose(oldpred[selection],saved.prediction_eV,rtol=1e-9,atol=1e-10)
        if level==4:
            for partition,selection in [('train',slice(0,73)),('test',slice(73,82))]:
                previous=pd.read_csv(v.OUT/f'current_raw_SFS65/split_{n:03d}/{partition}_predictions.csv',index_col=0).loc[ids[selection]]
                np.testing.assert_allclose(prediction[selection],previous.prediction_eV,rtol=1e-10,atol=1e-11)
    assert sha(path)==before;write(folder/'RESULT.json',dict(rows=rows,source_predictions_reproduced=True,no_fitting=True,descriptor_only_inference=True,UTC=b.now()))
    return rows


def preflight():
    proof=[]
    with no_fitting():
        for level in range(9):
            source,_=paths(level,0);original=read(source/'ENSEMBLE_FROZEN.json');bundle=b.load_reference_ensemble(source/'ENSEMBLE_FROZEN.json');maxdiff=0.
            for j,(item,m) in enumerate(zip(original['members'],bundle['members'])):
                fit,own,_,_=member_audit(level,0,j,item,m['model']);krr=m['model'].named_steps['krr'];L=factor(krr);B=m['model'][:-1].transform(X.loc[own,m['features']])
                value,latent,diagonal,cross=v.positive_variance(krr,L,B);K=krr._get_kernel(krr.X_fit_)
                direct=float(krr.alpha)+np.maximum(diagonal-np.einsum('ij,ji->i',cross,np.linalg.solve(K+float(krr.alpha)*np.eye(65),cross.T)),0.)
                np.testing.assert_allclose(value,direct,rtol=1e-6,atol=1e-8);maxdiff=max(maxdiff,float(np.max(abs(value-direct))))
            proof.append(dict(level=level,source_members_verified=20,variance_reference_checks=20,max_variance_direct_difference=maxdiff))
    write(OUT/'PREFLIGHT_PASSED.json',dict(passed=True,levels=9,members=180,checks=proof,outer_targets_assessed=False,UTC=b.now()))


def summarize(rows):
    data=pd.DataFrame(rows);assert len(data)==2700;summary=[]
    for (level,partition),g in data.groupby(['level','partition'],sort=True):
        assert len(g)==150 and g.split.nunique()==150
        entry=dict(level=int(level),feature_set='AtomF' if level==0 else f'AtomF+Rec{level}',partition=partition,protocol=METHOD,outer_splits=150)
        for key in ['MAE','RMSE','R2','MaxAE']:entry[key+'_mean']=float(g[key].mean());entry[key+'_std']=float(g[key].std(ddof=0))
        entry.update(maximum_split_MAE=float(g.MAE.max()),maximum_split_RMSE=float(g.RMSE.max()),maximum_individual_error=float(g.MaxAE.max()),negative_R2_splits=int((g.R2<0).sum()));summary.append(entry)
    data.to_csv(OUT/'PER_SPLIT_METRICS.csv',index=False);pd.DataFrame(summary).to_csv(OUT/'ALL_NINE_TRAIN_TEST_METRICS.csv',index=False)
    old=pd.read_csv(BASE/'ORIGINAL_SAVED_VS_SFS65_ALL_NINE.csv');combined=pd.concat([old,pd.DataFrame(summary)],ignore_index=True)
    assert len(combined)==54;combined.to_csv(OUT/'PAPER_BASELINE_NEW_ALL_NINE.csv',index=False)
    assert sources()==MANIFEST['source_sha256']
    write(OUT/'CALCULATIONS_COMPLETE.json',dict(passed=True,levels=9,splits_each=150,ensembles=1350,unchanged_native_KRRs=27000,new_KRR_fits=0,new_SFS_searches=0,
        calibration_rule_identical_to_Rec4=True,all_Rec4_results_reproduced=True,all2700_metric_groups_verified=True,all_source_ensemble_predictions_reproduced=True,
        all_rules_frozen_before_outer_assessment=True,fixed70_30_used=False,independent_audit_pending=True,UTC=b.now()))
    print(pd.DataFrame(summary).query("partition=='test'").to_string(index=False),flush=True)


def main():
    os.setpriority(os.PRIO_PROCESS,0,15);assert b.host()=='ancona';assert not (OUT/'run_manifest.json').exists();BASE_MAN=b.verify_runtime(BASE)
    protocol=dict(authorization='Run all9 D1 KRR feature levels with the exact new Rec4 query-weighting rule,all150 splits,to compare.',
        dataset='D1',n_compounds=82,levels=list(range(9)),outer_splits_each=150,KRR_members=20,source_protocol_sha256=BASE_MAN['protocol_sha256'],
        formula='u_j(x)=alpha_j+max(k_j(x,x)-k_j(x,F) @ inverse(K_j+alpha_j*I) @ k_j(F,x),0); c_j=mean_own8((error^2+1e-6)/u_j); w_j(x)=normalize(1/(c_j*u_j(x)))',
        EPS_eV_squared=EPS,workflow='One member-specific SFS65 BEFORE original KRR parameter tuning,features fixed over52/13 folds,final fit65,own8 calibration,outer73/9.',
        changes='Only final ensemble weighting;no new SFS,KRR training,preprocessing,parameter optimization,grid change,order selection or subset deletion.',
        numerical_reference='Verify saved coefficients with the exact original sklearn solve,not an alternative triangular solve. The identical Rec4 variance calculation remains unchanged.',
        assessment='All1350 rules frozen before any new outer scoring.All150 and all9 levels completed regardless of results.Preserve adverse cases. Reused development data,not fresh independent confirmation.',
        allowed_hosts=['ancona'],workers=WORKERS,BLAS_threads=1,source_sha256=sources(),started_UTC=b.now())
    write(OUT/'run_manifest.json',protocol);init();preflight();tasks=[(level,n) for level in range(9) for n in range(150)]
    with ProcessPoolExecutor(max_workers=WORKERS,mp_context=mp.get_context('spawn'),initializer=init) as executor:
        for count,task in enumerate(executor.map(freeze,tasks),1):
            if count%50==0:
                write(OUT/'progress.json',dict(stage='calibration',completed=count,total=1350,UTC=b.now()));print('WEIGHT_RULES_FROZEN',count,'/1350',flush=True)
        frozen={str(paths(level,n)[1]/'ENSEMBLE_FROZEN.json'):sha(paths(level,n)[1]/'ENSEMBLE_FROZEN.json') for level,n in tasks}
        write(OUT/'ALL1350_RULES_FROZEN.json',dict(sha256=frozen,UTC=b.now()));rows=[]
        for count,entries in enumerate(executor.map(assess,tasks),1):
            rows+=entries
            if count%50==0:
                write(OUT/'progress.json',dict(stage='assessment',completed=count,total=1350,UTC=b.now()));print('ENSEMBLES_ASSESSED',count,'/1350',flush=True)
    assert all(sha(path)==value for path,value in frozen.items());summarize(rows)
    write(OUT/'progress.json',dict(stage='calculations_complete',completed=1350,total=1350,independent_audit_pending=True,UTC=b.now()))


if __name__=='__main__':
    try:
        with threadpool_limits(1):main()
    except Exception:
        write(OUT/'FAILED.json',dict(traceback=traceback.format_exc(),UTC=b.now()));raise
