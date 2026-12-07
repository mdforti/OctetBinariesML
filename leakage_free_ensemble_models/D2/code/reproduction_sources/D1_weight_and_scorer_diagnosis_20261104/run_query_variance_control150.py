"""D1 Rec4:validation-calibrated query-dependent precision for unchanged KRRs.

Kernel predictive variance is conditional on fitted features and parameters.
This is a point-weighting experiment,not a calibrated posterior or guarantee.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import gzip,json,multiprocessing as mp,os,sys,time,traceback
sys.dont_write_bytecode=True
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
sys.path.insert(0,'/home/users/kumarrn7/2025_octetbinaryiesml/D1_weight_and_scorer_diagnosis_20261104')
import run_inverse_validation_control as q
import joblib,numpy as np,pandas as pd
from scipy.linalg import cholesky,solve_triangular,cho_solve
from sklearn.kernel_ridge import KernelRidge
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF,DotProduct,ConstantKernel
from threadpoolctl import threadpool_limits
r=q.r;s=q.s
OUT=Path('/home/storage/kumarrn7/octet_binaries_ml/d1_weight_and_scorer_diagnosis_20261104/query_variance_control_full150')
POOLS=tuple(q.POOLS)
EPS=1e-6
METHOD='validation_calibrated_query_precision'
MANIFEST=None


def sources():
    paths=[Path(__file__),Path(q.__file__),Path(r.__file__),q.OUT/'RESULTS_READY.json',q.OUT/'ALL150_TRAIN_TEST_METRICS.csv',s.BASE/'ALL_1350_VERIFIED.json',r.OUT/'RESULTS_READY.json']
    return {str(p):s.sha(p) for p in paths}


def init():
    global MANIFEST
    q.initialize();MANIFEST=s.read(OUT/'run_manifest.json');assert sources()==MANIFEST['source_sha256']


def positive_variance(krr,L,values):
    cross=krr._get_kernel(values,krr.X_fit_)
    diagonal=np.diag(krr._get_kernel(values))
    solved=solve_triangular(L,cross.T,lower=True,check_finite=True)
    latent=diagonal-np.sum(solved*solved,axis=0)
    tolerance=1e-9*np.maximum(1,abs(diagonal))
    assert np.all(latent>=-tolerance),(latent.min(),tolerance.max())
    # Truncate negative floating-point roundoff only;no clipping of positive risk.
    result=float(krr.alpha)+np.maximum(latent,0.)
    assert np.isfinite(result).all() and (result>0).all()
    return result,latent,diagonal,cross


def native_gp_kernel(krr):
    if krr.kernel=='rbf':return RBF(length_scale=np.sqrt(1/(2*krr.gamma)),length_scale_bounds='fixed')
    assert krr.kernel=='poly' and krr.gamma>0 and krr.coef0>=0
    return (ConstantKernel(krr.gamma,constant_value_bounds='fixed')*DotProduct(sigma_0=np.sqrt(krr.coef0/krr.gamma),sigma_0_bounds='fixed'))**krr.degree


def preflight():
    proof=[]
    for pool,n,j in [(POOLS[0],0,0),(POOLS[0],0,3),(POOLS[1],0,3),(POOLS[1],119,14)]:
        source=q.source_path(pool,n)/'ENSEMBLE_FROZEN.json';bundle=q.bundle_for(pool,source);member=bundle['members'][j]
        model=member['model'];krr=model.named_steps['krr'];part,fit,own,_,_=s.context(n,j)
        B=model[:-1].transform(s.X.loc[own,member['features']]);K=krr._get_kernel(krr.X_fit_);Ky=K+float(krr.alpha)*np.eye(65);L=cholesky(Ky,lower=True)
        value,latent,diag,cross=positive_variance(krr,L,B)
        direct=diag-np.einsum('ij,ji->i',cross,np.linalg.solve(Ky,cross.T))
        np.testing.assert_allclose(latent,direct,rtol=1e-8,atol=1e-9)
        # A fixed equivalent GP is an independent diagnostic only;the saved KRR is never refitted.
        gp=GaussianProcessRegressor(kernel=native_gp_kernel(krr),alpha=float(krr.alpha),optimizer=None,normalize_y=False).fit(krr.X_fit_,s.Y.loc[fit].to_numpy())
        mean,std=gp.predict(B,return_std=True)
        expected=model.predict(s.X.loc[own,member['features']])
        np.testing.assert_allclose(mean,expected,rtol=1e-7,atol=1e-8)
        np.testing.assert_allclose(std*std+float(krr.alpha),value,rtol=1e-7,atol=1e-8)
        proof.append(dict(pool=pool,split=n,member=j,variance_min=float(value.min()),variance_max=float(value.max()),
            direct_solve_verified=True,equivalent_fixed_GP_verified=True,maximum_mean_difference=float(np.max(abs(mean-expected)))))
    s.write(OUT/'PREFLIGHT_PASSED.json',dict(passed=True,cases=proof,GP_fits_for_reference_only=4,new_KRR_fits=0,outer_assessed=False,utc=s.b.now()))


def freeze(task):
    pool,n=task;source=q.source_path(pool,n)/'ENSEMBLE_FROZEN.json';before=s.sha(source);bundle=q.bundle_for(pool,source)
    records=[];factors=[];proof=[]
    with (threadpool_limits(1),patch.object(KernelRidge,'fit',side_effect=AssertionError('No KRR fitting')),
          patch.object(StandardScaler,'fit',side_effect=AssertionError('No preprocessing fits')),
          patch.object(SimpleImputer,'fit',side_effect=AssertionError('No preprocessing fits')),
          patch.object(r.fs.SequentialFeatureSelector,'fit',side_effect=AssertionError('No SFS'))):
        for j,member in enumerate(bundle['members']):
            part,fit,own,_,audit=s.context(n,j);names=member['features'];model=member['model'];krr=model.named_steps['krr']
            A=model[:-1].transform(s.X.loc[fit,names]);np.testing.assert_array_equal(A,krr.X_fit_)
            K=krr._get_kernel(A);L=cholesky(K+float(krr.alpha)*np.eye(65),lower=True)
            dual=cho_solve((L,True),s.Y.loc[fit].to_numpy());np.testing.assert_allclose(dual,krr.dual_coef_,rtol=1e-7,atol=1e-8)
            B=model[:-1].transform(s.X.loc[own,names]);variance,latent,diagonal,cross=positive_variance(krr,L,B)
            pred=model.predict(s.X.loc[own,names]);np.testing.assert_allclose(cross@krr.dual_coef_,pred,rtol=1e-9,atol=1e-10)
            error2=(pred-s.Y.loc[own].to_numpy())**2
            scale=float(np.mean((error2+EPS)/variance));assert np.isfinite(scale) and scale>0
            # Leave one of the eight calibration residuals out when evaluating variance-shape usefulness.
            for i,compound in enumerate(own):
                keep=np.arange(8)!=i
                constant=float(np.mean(error2[keep])+EPS)
                adjusted=float(np.mean((error2[keep]+EPS)/variance[keep])*variance[i])
                proof.append(dict(pool=pool,split=n,member=j,compound=compound,squared_error=float(error2[i]),kernel_variance=float(variance[i]),
                    constant_leave_one_out_variance=constant,query_leave_one_out_variance=adjusted,
                    constant_NLL=float(.5*(np.log(constant)+error2[i]/constant)),query_NLL=float(.5*(np.log(adjusted)+error2[i]/adjusted))))
            records.append(dict(member=j,features=names,fit_compounds=fit,own_validation_compounds=own,alpha=float(krr.alpha),
                own_predictions=pred.tolist(),own_squared_errors=error2.tolist(),own_kernel_variance=variance.tolist(),calibration_scale=scale,
                own_MSE=float(np.mean(error2)),source_weight=float(member['weight'])))
            factors.append(L)
    assert s.sha(source)==before
    folder=OUT/pool/f'split_{n:03d}';factorpath=folder/'FACTORS.npz';s.save_npz(factorpath,L=np.asarray(factors))
    s.write(folder/'ENSEMBLE_FROZEN.json',dict(method=METHOD,pool=pool,split=n,source_ensemble=str(source),source_sha256=before,
        factor_path=str(factorpath),factor_sha256=s.sha(factorpath),members=records,training_compounds=bundle['training_compounds'],
        formula='u_j(x)=alpha_j+max(k_j(x,x)-k_j(x,F) @ inverse(K_j+alpha_j*I) @ k_j(F,x),0); c_j=mean_own8((error^2+1e-6)/u_j); w_j(x)=normalize(1/(c_j*u_j(x)))',
        fixed70_30_used=False,new_KRR_fits=0,new_SFS_searches=0,utc=s.b.now()))
    s.atomic(folder/'VALIDATION_DIAGNOSIS.json.gz',gzip.compress(json.dumps(proof,allow_nan=False).encode(),mtime=0))
    return task


def predict_from_frozen(path,query):
    """Only descriptors enter this inference routine;no targets or fitting."""
    if 'energy_diff' in query.columns:raise ValueError('Descriptors only')
    spec=s.read(path);source=Path(spec['source_ensemble']);assert s.sha(source)==spec['source_sha256']
    assert s.sha(spec['factor_path'])==spec['factor_sha256'];bundle=q.bundle_for(spec['pool'],source)
    with np.load(spec['factor_path']) as value:factors=value['L'].copy()
    predictions=[];variances=[]
    for j,(d,member) in enumerate(zip(spec['members'],bundle['members'])):
        assert d['features']==member['features'] and d['member']==j
        model=member['model'];features=query.loc[:,d['features']].astype(float).replace([np.inf,-np.inf],np.nan)
        values=model[:-1].transform(features);variance,*_=positive_variance(model.named_steps['krr'],factors[j],values)
        predictions.append(model.predict(features));variances.append(d['calibration_scale']*variance)
    components=np.asarray(predictions).T;uncertainty=np.asarray(variances).T
    weights=1/uncertainty;weights/=weights.sum(axis=1,keepdims=True)
    assert np.isfinite(weights).all() and (weights>0).all();np.testing.assert_allclose(weights.sum(axis=1),1,rtol=1e-12,atol=1e-12)
    pred=np.sum(components*weights,axis=1)
    independent=np.array([sum(float(p)*float(w) for p,w in zip(a,b)) for a,b in zip(components,weights)])
    np.testing.assert_allclose(pred,independent,rtol=1e-12,atol=1e-12)
    return pred,components,weights,uncertainty


def assess(task):
    pool,n=task;assert (OUT/'ALL300_ENSEMBLE_RULES_FROZEN.json').exists();path=OUT/pool/f'split_{n:03d}/ENSEMBLE_FROZEN.json';before=s.sha(path)
    spec=s.read(path);part=r.MANIFEST['protocol']['partitions'][n];rows=[]
    with (threadpool_limits(1),patch.object(KernelRidge,'fit',side_effect=AssertionError('No assessment fitting')),
          patch.object(StandardScaler,'fit',side_effect=AssertionError('No assessment fitting')),
          patch.object(SimpleImputer,'fit',side_effect=AssertionError('No assessment fitting')),
          patch.object(r.fs.SequentialFeatureSelector,'fit',side_effect=AssertionError('No assessment fitting'))):
        for partition,ids in [('train',part['training_compounds']),('test',part['test_compounds'])]:
            pred,parts,weights,uncertainty=predict_from_frozen(path,s.X.loc[ids])
            frame=pd.DataFrame(dict(reference_eV=s.Y.loc[ids],prediction_eV=pred),index=ids)
            loss=s.metric(frame);manual=r.scalar_metrics(frame)
            for key in loss:np.testing.assert_allclose(loss[key],manual[key],rtol=1e-10,atol=1e-11)
            frame.to_csv(path.parent/(partition+'_predictions.csv'),index_label='compound')
            s.save_npz(path.parent/(partition+'_details.npz'),components=parts,weights=weights,calibrated_variance=uncertainty)
            rows.append(dict(pool=pool,method=METHOD,split=n,partition=partition,**loss))
    assert s.sha(path)==before
    s.write(path.parent/'RESULT.json',dict(rows=rows,descriptor_only_inference=True,no_fitting=True,utc=s.b.now()))
    return rows


def report(rows):
    frame=pd.DataFrame(rows);assert len(frame)==600;summary=[]
    for (pool,partition),group in frame.groupby(['pool','partition'],sort=False):
        assert len(group)==150;entry=dict(pool=pool,method=METHOD,partition=partition,outer_splits=150)
        for key in ('MAE','RMSE','R2','MaxAE'):entry[key+'_mean']=float(group[key].mean());entry[key+'_std']=float(group[key].std(ddof=0))
        entry.update(maximum_split_MAE=float(group.MAE.max()),maximum_split_RMSE=float(group.RMSE.max()),maximum_individual_error=float(group.MaxAE.max()),negative_R2_splits=int((group.R2<0).sum()))
        summary.append(entry)
    frame.to_csv(OUT/'PER_SPLIT_METRICS.csv',index=False);pd.DataFrame(summary).to_csv(OUT/'ALL150_TRAIN_TEST_METRICS.csv',index=False)
    assert sources()==MANIFEST['source_sha256']
    s.write(OUT/'RESULTS_READY.json',dict(passed=True,pools=2,outer_splits_each=150,KRR_members=20,unchanged_KRR_models=6000,
        new_KRR_fits=0,new_SFS_searches=0,all300_rules_frozen_before_outer_assessment=True,all600_metric_groups_verified=True,
        all6000_source_models_and_factorizations_verified=True,query_dependent_weights=True,own8_only_calibration=True,
        fixed70_30_used=False,descriptor_only_inference=True,automatic_adoption=False,utc=s.b.now()))
    (OUT/'REPORT.txt').write_text(__doc__+'\n\n'+pd.DataFrame(summary).to_string(index=False)+'\n');print(pd.DataFrame(summary).to_string(index=False),flush=True)


def main():
    os.setpriority(os.PRIO_PROCESS,0,15);q.initialize();assert not (OUT/'run_manifest.json').exists()
    s.write(OUT/'run_manifest.json',dict(authorization='Continue investigating actual failure mechanisms without another SFS or changing the trained KRRs.',
        question='Does the same member vary in reliability by query? Combine exact saved predictions by validation-calibrated kernel predictive precision.',
        scope='Both completed D1 Rec4 raw-SFS65 and scaled-SFS65 pools;all82 compounds,150 original73/9 splits,20 original65/8 members.',
        formula='u_j(x)=alpha_j+k_j(x,x)-k_j(x,F) @ inverse(K_j+alpha_j*I) @ k_j(F,x); c_j=mean_own8((error^2+1e-6)/u_j); w_j(x)=normalize(1/(c_j*u_j(x)))',
        limitations='Conditional kernel variance ignores feature/parameter-selection uncertainty and model bias. Overlapping KRRs are correlated. This is an experimental point-weighting rule,no justified calibrated combined posterior. Own8 calibration does not give independent training accuracy.',
        assessment='Freeze all300 rules before outer assessment;all150 splits and metrics retained,no outcome stopping or automatic adoption. Previously exposed development partitions,not independent confirmation.',
        reference='Rasmussen and Williams2006Chapter2 kernel predictive variance;Cao and Fleet2015 point-dependent precision warns misspecified experts can be overconfident. Our validation scale is an adaptation,not their exact gPoE.',
        source_sha256=sources(),workers=4,BLAS_threads=1,new_KRR_fits=0,new_SFS=0,started_utc=s.b.now()))
    init();preflight();tasks=[(pool,n) for pool in POOLS for n in range(150)]
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn'),initializer=init) as executor:
        for count,result in enumerate(executor.map(freeze,tasks),1):
            if count%25==0:print('QUERY_RULES_FROZEN',count,'/300',flush=True)
        frozen={str(OUT/pool/f'split_{n:03d}/ENSEMBLE_FROZEN.json'):s.sha(OUT/pool/f'split_{n:03d}/ENSEMBLE_FROZEN.json') for pool,n in tasks}
        s.write(OUT/'ALL300_ENSEMBLE_RULES_FROZEN.json',dict(sha256=frozen,utc=s.b.now()))
        diagnostics=[]
        for pool,n in tasks:diagnostics+=json.loads(gzip.decompress((OUT/pool/f'split_{n:03d}/VALIDATION_DIAGNOSIS.json.gz').read_bytes()))
        diagnostic=pd.DataFrame(diagnostics);assert len(diagnostic)==48000;diagnostic.to_csv(OUT/'TRAINING_VALIDATION_VARIANCE_DIAGNOSIS.csv',index=False)
        diagnostic.groupby('pool')[['constant_NLL','query_NLL']].mean().to_csv(OUT/'VALIDATION_LEAVE_ONE_RESIDUAL_OUT_NLL.csv')
        rows=[]
        for count,result in enumerate(executor.map(assess,tasks),1):
            rows+=result
            if count%25==0:print('QUERY_WEIGHT_ASSESSED',count,'/300',flush=True)
    assert all(s.sha(p)==v for p,v in frozen.items());report(rows)


if __name__=='__main__':
    try:
        with threadpool_limits(1):main()
    except Exception:
        s.write(OUT/'FAILED.json',dict(traceback=traceback.format_exc(),utc=s.b.now()));raise
