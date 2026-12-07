"""Exact fixed-pool control:plain own8 inverse-MSE weights,all150 D1 Rec4 splits."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import gzip,hashlib,json,multiprocessing as mp,os,sys,time,traceback,statistics,math
sys.dont_write_bytecode=True
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
sys.path.insert(0,'/home/users/kumarrn7/2025_octetbinaryiesml/D1_rec4_scaled_sfs65_test')
import run_scaled_sfs65_150 as r
import joblib,numpy as np,pandas as pd
from sklearn.kernel_ridge import KernelRidge
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from threadpoolctl import threadpool_limits
s=r.s
OUT=Path('/home/storage/kumarrn7/octet_binaries_ml/d1_weight_and_scorer_diagnosis_20261104/inverse_weight_control')
POOLS={'current_raw_SFS65':s.BASE,'completed_scaled_SFS65':r.OUT}


def initialize():r.init()


def source_path(pool,n):
    return POOLS[pool]/(f'level_04/split_{n:03d}' if pool=='current_raw_SFS65' else f'split_{n:03d}')


def bundle_for(pool,path):
    return s.b.load_reference_ensemble(path) if pool=='current_raw_SFS65' else r.load_frozen(path)


def freeze(pool,n):
    root=source_path(pool,n);source=root/'ENSEMBLE_FROZEN.json';old=s.read(source)
    ids=r.MANIFEST['protocol']['partitions'][n]['training_compounds'];assert old['training_compounds']==ids
    if pool=='current_raw_SFS65':P=pd.read_csv(root/'MEMBER_VALIDATION_predictions.csv',index_col=0).loc[ids].to_numpy()
    else:
        with np.load(root/'MEMBER_VALIDATION.npz') as a:P=a['P'].copy()
    assert P.shape==(73,20) and np.array_equal(np.isfinite(P).sum(axis=0),np.full(20,8))
    y=s.Y.loc[ids].to_numpy();risk=np.array([np.mean((P[np.isfinite(P[:,j]),j]-y[np.isfinite(P[:,j])])**2) for j in range(20)])
    inverse=1/(risk+1e-6);inverse/=inverse.sum()
    np.testing.assert_allclose(inverse,old['weight_learning']['individual_inverse_validation_weights'],rtol=1e-10,atol=1e-11)
    assert not old['weight_learning']['fixed_70_30_error_mix_used']
    s.write(OUT/pool/f'weights_{n:03d}.json',dict(method='plain_inverse_own8_MSE_weights',pool=pool,split=n,
        source_ensemble=str(source),source_ensemble_sha256=s.sha(source),training_compounds=ids,weights=inverse.tolist(),
        member_validation_MSE=risk.tolist(),source_trust=old['weight_learning']['inverse_weight_trust'],
        source_weights=[v['weight'] for v in old['members']],fixed70_30_used=False,all_twenty_original_KRRs_unchanged=True,
        coefficient_rule='normalize(1/(own8_MSE+1e-6));no fitted shrinkage coefficient',utc=s.b.now()))


def assess(task):
    pool,n=task;assert (OUT/'ALL300_WEIGHT_VECTORS_FROZEN.json').exists()
    frozen=OUT/pool/f'weights_{n:03d}.json';spec=s.read(frozen)
    source=Path(spec['source_ensemble']);assert s.sha(source)==spec['source_ensemble_sha256']
    before=s.sha(frozen);bundle=bundle_for(pool,source);source_weights=np.asarray([m['weight'] for m in bundle['members']])
    np.testing.assert_array_equal(source_weights,spec['source_weights'])
    part=r.MANIFEST['protocol']['partitions'][n];rows=[];points=[]
    with (threadpool_limits(1),patch.object(KernelRidge,'fit',side_effect=AssertionError('No KRR fits')),
          patch.object(StandardScaler,'fit',side_effect=AssertionError('No scaler fits')),
          patch.object(SimpleImputer,'fit',side_effect=AssertionError('No imputer fits')),
          patch.object(r.fs.SequentialFeatureSelector,'fit',side_effect=AssertionError('No SFS'))):
        for partition,ids in [('train',part['training_compounds']),('test',part['test_compounds'])]:
            _,components=s.b.predict_ensemble(bundle,s.X.loc[ids]);P=components.to_numpy();truth=s.Y.loc[ids].to_numpy()
            reference=source.parent/((('Train' if partition=='train' else 'Test')+'_predictions.csv') if pool=='current_raw_SFS65' else (r.METHOD+'_'+partition+'.csv'))
            saved=pd.read_csv(reference,index_col=0).loc[ids]
            np.testing.assert_allclose(P@source_weights,saved.prediction_eV,rtol=1e-9,atol=1e-10)
            for method,weights in [('source_learned_shrinkage',source_weights),('plain_inverse_own8_MSE',np.asarray(spec['weights']))]:
                pred=P@weights;frame=pd.DataFrame(dict(reference_eV=truth,prediction_eV=pred),index=ids)
                metrics=s.metric(frame);independent=r.scalar_metrics(frame)
                for key in metrics:np.testing.assert_allclose(metrics[key],independent[key],rtol=1e-10,atol=1e-11)
                rows.append(dict(pool=pool,method=method,split=n,partition=partition,**metrics))
                for c,y,value in zip(ids,truth,pred):points.append(dict(pool=pool,method=method,split=n,partition=partition,compound=c,reference_eV=float(y),prediction_eV=float(value)))
    assert s.sha(frozen)==before and s.sha(source)==spec['source_ensemble_sha256']
    s.atomic(OUT/pool/f'assessment_{n:03d}.json.gz',gzip.compress(json.dumps(dict(rows=rows,points=points),allow_nan=False).encode(),mtime=0))
    return rows


def main():
    os.setpriority(os.PRIO_PROCESS,0,15);initialize();start=time.monotonic()
    assert not (OUT/'run_manifest.json').exists()
    sourcefiles=[Path(__file__),Path(r.__file__),s.BASE/'ALL_1350_VERIFIED.json',r.OUT/'RESULTS_READY.json',
        s.b.SOURCE/'validation_weight_shrinkage.py']
    digests={str(p):s.sha(p) for p in sourcefiles}
    protocol=dict(scope='All150 original outer73/9 splits in each of two already completed Rec4 pools.Each retains the exact20 fitted KRRs,features,parameters and preprocessing.',
        primary_control='Remove the fitted sparse-OOB shrinkage coefficient;use the already available normalized inverse own8 validation MSE vector.',
        source_pools={k:str(v) for k,v in POOLS.items()},rule='w_j=1/(MSE_j+1e-6),normalized across20;no70/30,no extra model or grid change',
        assessment='Freeze all300 weight vectors before any new outer assessment.Preserve all cases and metrics.No automatic adoption.Exploratory development data,not fresh method-selection confirmation.',
        new_SFS=0,new_KRR_fits=0,source_sha256=digests,workers=4,BLAS_threads=1,started_utc=s.b.now())
    s.write(OUT/'run_manifest.json',protocol)
    tasks=[(pool,n) for pool in POOLS for n in range(150)]
    for pool,n in tasks:freeze(pool,n)
    frozen={str(OUT/pool/f'weights_{n:03d}.json'):s.sha(OUT/pool/f'weights_{n:03d}.json') for pool,n in tasks}
    s.write(OUT/'ALL300_WEIGHT_VECTORS_FROZEN.json',dict(sha256=frozen,utc=s.b.now()))
    rows=[]
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn'),initializer=initialize) as executor:
        for count,result in enumerate(executor.map(assess,tasks),1):
            rows+=result
            if count%25==0:print('ASSESSED_FIXED_POOLS',count,'/300',flush=True)
    frame=pd.DataFrame(rows);table=[]
    for (pool,method,partition),group in frame.groupby(['pool','method','partition'],sort=False):
        assert len(group)==150
        result=dict(pool=pool,method=method,partition=partition,outer_splits=150)
        for key in ('MAE','RMSE','R2','MaxAE'):result[key+'_mean']=float(group[key].mean());result[key+'_std']=float(group[key].std(ddof=0))
        result.update(maximum_split_MAE=float(group.MAE.max()),maximum_split_RMSE=float(group.RMSE.max()),maximum_individual_error=float(group.MaxAE.max()),negative_R2_splits=int((group.R2<0).sum()))
        table.append(result)
    frame.to_csv(OUT/'PER_SPLIT_METRICS.csv',index=False);pd.DataFrame(table).to_csv(OUT/'ALL150_TRAIN_TEST_METRICS.csv',index=False)
    assert all(s.sha(Path(p))==v for p,v in digests.items()) and all(s.sha(Path(p))==v for p,v in frozen.items())
    s.write(OUT/'RESULTS_READY.json',dict(passed=True,pools=2,outer_splits_each=150,all300_weight_vectors_frozen_before_assessment=True,
        all1200_metric_groups_independently_verified=True,all_models_unchanged=True,new_SFS=0,new_KRR_fits=0,fixed70_30_used=False,
        source_prediction_components_reproduced=True,no_automatic_adoption=True,seconds=time.monotonic()-start,utc=s.b.now()))
    (OUT/'REPORT.txt').write_text(__doc__+'\n\n'+pd.DataFrame(table).to_string(index=False)+'\n')
    print(pd.DataFrame(table).to_string(index=False),flush=True)


if __name__=='__main__':
    try:
        with threadpool_limits(1):main()
    except Exception:
        s.write(OUT/'FAILED.json',dict(traceback=traceback.format_exc(),utc=s.b.now()));raise
