"""Verify every saved scaled member, pack two levels and compare all150 outcomes."""
from pathlib import Path
import gzip,json,os,signal,sys,time,hashlib
from unittest.mock import patch
import h5py,numpy as np,pandas as pd
from scipy.linalg import cholesky,cho_solve
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import KFold,ShuffleSplit,ParameterGrid
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from threadpoolctl import threadpool_limits
import common as c
import core,infrastructure
from predict import from_result,predict_archive,ArrayKRR
ROOT=c.ROOT;STOP=False;CONTINUE=False

def stopped(sig,frame):
    global STOP,CONTINUE
    STOP=True;CONTINUE=sig==signal.SIGUSR1

def metric(y,p):
    e=np.asarray(p)-np.asarray(y);den=np.sum((y-np.mean(y))**2);assert den>0
    return np.asarray([np.mean(abs(e)),np.sqrt(np.mean(e*e)),1-np.sum(e*e)/den,np.max(abs(e))])

def statistics(a):
    a=np.asarray(a);n=len(a);mean=a.mean(axis=0);var=a.var(axis=0);eps=np.finfo(float).eps
    constant=var<=n*eps*var+(n*mean*eps)**2;scale=np.sqrt(var);scale[constant]=1.
    return np.median(a,axis=0),mean,var,scale

def check_stats(record,a):
    median,mean,var,scale=statistics(a)
    for key,expected in [('median',median),('mean',mean),('var',var),('scale',scale)]:np.testing.assert_allclose(record[key],expected,rtol=1e-10,atol=1e-12)

def verify_member(value,inp,p):
    c.validate_result(value,inp);X,y,V,v,Q=c.frames(inp,p);T=X.loc[:,value['features']];z=value['scaler']
    record=dict(z,median=value['median']);check_stats(record,T.to_numpy())
    A=np.asarray(value['X_fit']);expected=(T.to_numpy()-np.asarray(z['mean']))/np.asarray(z['scale'])
    np.testing.assert_allclose(A,expected,rtol=1e-11,atol=1e-12)
    raw=X.to_numpy()
    assert len(value['sfs']['SFS_fold_preprocessing'])==10
    for rec,(a,b) in zip(value['sfs']['SFS_fold_preprocessing'],KFold(10,shuffle=True,random_state=42).split(X)):
        assert rec['fit_compounds']==X.iloc[a].index.tolist() and rec['validation_compounds']==X.iloc[b].index.tolist()
        assert rec['samples']==len(a) and len(a) in [58,59] and len(b) in [6,7];check_stats(rec,raw[a])
    model=from_result(value);runtime=core.prepare_member(model,value['features']);prediction,score=core.member_prediction_and_score(runtime,Q)
    np.testing.assert_allclose(prediction,value['prediction'],rtol=1e-8,atol=1e-9);np.testing.assert_allclose(score,value['score'],rtol=1e-8,atol=1e-9)
    recomputed=core.calibrate_member(runtime,V,v,X.index.tolist())['calibration_scale']
    np.testing.assert_allclose(recomputed,value['calibration_scale'],rtol=1e-8,atol=1e-10)
    K=model.krr._get_kernel(model.krr.X_fit_);np.testing.assert_allclose((K+model.krr.alpha*np.eye(65))@np.asarray(value['dual']),y.to_numpy(),rtol=1e-7,atol=1e-8)
    for rec,(a,b) in zip(value['tuning_fold_preprocessing'],ShuffleSplit(10,test_size=.2,random_state=42).split(T)):
        assert rec['fit_compounds']==T.iloc[a].index.tolist() and rec['validation_compounds']==T.iloc[b].index.tolist()
        check_stats(rec,T.iloc[a].to_numpy())
        mean=np.asarray(rec['mean']);scale=np.asarray(rec['scale']);fit=np.array((T.iloc[a].to_numpy()-mean)/scale,order='F');held=(T.iloc[b].to_numpy()-mean)/scale
        krr=ArrayKRR(fit,np.empty(len(a)),value['params']);k=krr._get_kernel(fit);factor=cholesky(k+krr.alpha*np.eye(len(a)),lower=True)
        dual=cho_solve((factor,True),y.iloc[a].to_numpy());loss=np.mean((krr._get_kernel(held,fit)@dual-y.iloc[b].to_numpy())**2)
        np.testing.assert_allclose(loss,np.asarray(value['cv_mse'])[value['candidate'],rec['fold']],rtol=1e-7,atol=1e-9)
    return prediction,score

def array(h,name,shape,dtype='f8',fill=np.nan):
    return h.create_dataset(name,shape=shape,dtype=dtype,fillvalue=fill,compression='gzip',compression_opts=3,shuffle=True)

def one_level(p,d,level):
    folder=ROOT/'D1/models';folder.mkdir(parents=True,exist_ok=True);output=folder/('level_%02d.h5'%level)
    receipt=ROOT/'analysis/verification'/('level_%02d.json'%level)
    if receipt.exists():
        result=json.loads(receipt.read_text());assert result['passed'] and result['scientific_protocol_sha256']==p['scientific_protocol_sha256'] and c.sha(output)==result['archive_sha256'];return result
    names=p['features'][str(level)];cols=[d['names'].index(n) for n in names];X=pd.DataFrame(np.array(d['X'][:,cols],order='F'),index=d['ids'],columns=names)
    source=p['raw_baselines'][str(level)];assert c.sha(ROOT/source['file'])==source['sha256']
    with np.load(ROOT/source['file'],allow_pickle=False) as z:baseline={k:z[k].copy() for k in z.files}
    partial=output.with_suffix('.partial.h5');audit_raw=[];sources={};grid=list(ParameterGrid(p['tuning']['grid']))
    with h5py.File(partial,'w') as h:
        h.attrs.update(format='octet_scaled_krr_v1',packing_complete=False,dataset='D1',level=level,target_units='eV/atom',fixed70_30_used=False,
            scientific_protocol_sha256=p['scientific_protocol_sha256'],learning_manifest_sha256=c.sha(ROOT/'code/EXECUTION_MANIFEST.json'),
            infrastructure_manifest_sha256=os.environ['OCTET_INFRASTRUCTURE_SHA256'],candidate_grid_json=json.dumps(grid),weighting_method=core.METHOD)
        h.create_dataset('feature_names',data=np.asarray(names,dtype=h5py.string_dtype()));h.create_dataset('compound_ids',data=np.asarray(d['ids'],dtype=h5py.string_dtype()))
        h.create_dataset('raw_descriptors',data=X.to_numpy());h.create_dataset('target_eV_per_atom',data=d['y']);h.create_dataset('fit_index',data=d['fit']);h.create_dataset('validation_index',data=d['validation'])
        h.create_dataset('outer_train_index',data=d['outer_train']);h.create_dataset('outer_test_index',data=d['outer_test'])
        dim=len(names)
        for name in ['median','scaler_mean','scaler_var','scaler_scale']:array(h,name,(150,20,dim))
        array(h,'selected_mask',(150,20,dim),'?',False);array(h,'X_fit',(150,20,65,dim));array(h,'dual',(150,20,65));array(h,'cv_mse',(150,20,33,10))
        array(h,'candidate',(150,20),'i2',-1);array(h,'fit_matrix_order',(150,20),'S1',b'C');array(h,'calibration_scale',(150,20))
        for name in ['prediction','score']:array(h,name,(150,20,82))
        for name in ['ensemble_prediction','raw_ensemble_prediction']:array(h,name,(150,82))
        array(h,'ensemble_weights',(150,82,20));array(h,'metrics',(150,2,4));array(h,'raw_metrics',(150,2,4))
        for split in range(150):
            if STOP:return None
            path=ROOT/'checkpoints'/('L%02d_s%03d.json.gz'%(level,split));sources[path.name]=c.sha(path)
            with gzip.open(path,'rt') as f:record=json.load(f)
            assert record['complete'] and len(record['members'])==20 and record['scientific_protocol_sha256']==p['scientific_protocol_sha256']
            predictions=[];risks=[]
            for member in range(20):
                if STOP:return None
                value=record['members'][str(member)];inp=c.make_input(p,d,level,split,member);pred,score=verify_member(value,inp,p)
                ix=value['selected_indices'];mask=np.zeros(dim,dtype=bool);mask[ix]=True;h['selected_mask'][split,member]=mask
                for name,values in [('median',value['median']),('scaler_mean',value['scaler']['mean']),('scaler_var',value['scaler']['var']),('scaler_scale',value['scaler']['scale'])]:
                    row=np.full(dim,np.nan);row[ix]=values;h[name][split,member]=row
                fit=np.full((65,dim),np.nan);fit[:,ix]=value['X_fit'];h['X_fit'][split,member]=fit
                for name in ['dual','cv_mse','candidate','calibration_scale','prediction','score']:h[name][split,member]=value[name]
                h['fit_matrix_order'][split,member]=value['fit_matrix_order'].encode()
                audit={k:value[k] for k in ['input_signature','fit_compounds','validation_compounds','sfs','tuning_fold_preprocessing','elapsed_seconds']}
                audit_raw.append(c.canonical(audit));predictions.append(pred);risks.append(value['calibration_scale']*score)
            prediction,weights=core.combine(np.asarray(predictions).T,np.asarray(risks).T);h['ensemble_prediction'][split]=prediction;h['ensemble_weights'][split]=weights
            raw,raww=core.combine(baseline['prediction'][split].T,(baseline['score'][split]*baseline['calibration_scale'][split,:,None]).T)
            np.testing.assert_allclose(raw,baseline['ensemble_prediction'][split],rtol=1e-9,atol=1e-10);np.testing.assert_allclose(raww,baseline['ensemble_weights'][split],rtol=1e-9,atol=1e-10)
            h['raw_ensemble_prediction'][split]=raw
            for part,ix in enumerate([d['outer_train'][split],d['outer_test'][split]]):
                h['metrics'][split,part]=metric(d['y'][ix],prediction[ix]);rawmetric=metric(d['y'][ix],raw[ix]);h['raw_metrics'][split,part]=rawmetric
                np.testing.assert_allclose(rawmetric,baseline['metrics'][split,part],rtol=1e-9,atol=1e-10)
            if split%10==0:print(json.dumps(dict(level=level,verified_splits=split+1)),flush=True)
        offsets=np.cumsum([0]+[len(v) for v in audit_raw],dtype=np.int64);h.create_dataset('audit_offsets',data=offsets);h.create_dataset('audit_bytes',data=np.frombuffer(b''.join(audit_raw),dtype='u1'),compression='gzip',compression_opts=3)
        h.attrs['packing_complete']=True
    for split in [0,149]:
        pred,_,weights=predict_archive(partial,split,X)
        with h5py.File(partial,'r') as h:
            np.testing.assert_allclose(pred,h['ensemble_prediction'][split],rtol=1e-9,atol=1e-10);np.testing.assert_allclose(weights,h['ensemble_weights'][split],rtol=1e-9,atol=1e-10)
        query=X.iloc[:1].copy();query.index=['unlabelled_new_query'];predict_archive(partial,split,query)
    partial.replace(output)
    value=dict(passed=True,level=level,scientific_protocol_sha256=p['scientific_protocol_sha256'],archive=str(output.relative_to(ROOT)),archive_sha256=c.sha(output),
        final_scaled_members=3000,outer_splits=150,all600_scaled_and_raw_metric_groups_replayed=True,
        native_member_predictions_scores_calibrations_replayed=True,all_SFS_and_tuning_scaler_boundaries_verified=True,
        chosen_CV_scores_independently_recomputed=30000,descriptor_only_archive_prediction_passed=True,new_fits=0,source_checkpoint_sha256=sources)
    c.atomic_json(receipt,value);return value

def main():
    for sig in [signal.SIGUSR1,signal.SIGTERM,signal.SIGINT]:signal.signal(sig,stopped)
    p=infrastructure.verify();d=c.load_data(p);receipts=[]
    with threadpool_limits(1),patch.object(KernelRidge,'fit',side_effect=AssertionError('No fitting during verification')),patch.object(StandardScaler,'fit',side_effect=AssertionError('No scaler fitting during verification')),patch.object(SimpleImputer,'fit',side_effect=AssertionError('No imputer fitting during verification')):
        for level in [0,4]:
            result=one_level(p,d,level)
            if result is None:sys.exit(75 if CONTINUE else 143)
            receipts.append(result)
    rows=[]
    for result in receipts:
        with h5py.File(ROOT/result['archive'],'r') as h:
            for scaled,name in [(True,'metrics'),(False,'raw_metrics')]:
                values=h[name][:]
                for split in range(150):
                    for part,partition in enumerate(['train','test']):
                        row=dict(dataset='D1',level=result['level'],scaled=scaled,split=split,partition=partition)
                        row.update(dict(zip(['MAE','RMSE','R2','MaxAE'],values[split,part])));rows.append(row)
    frame=pd.DataFrame(rows);assert len(frame)==1200
    dest=ROOT/'analysis';dest.mkdir(exist_ok=True);frame.to_csv(dest/'PER_SPLIT_METRICS.csv',index=False);summaries=[]
    for keys,group in frame.groupby(['level','scaled','partition']):
        assert len(group)==150;row=dict(zip(['level','scaled','partition'],keys));row.update(dataset='D1',n=150,negative_R2=int((group.R2<0).sum()))
        for name in ['MAE','RMSE','R2','MaxAE']:row['mean_'+name]=float(group[name].mean());row['std_'+name]=float(group[name].std(ddof=0))
        row.update(maximum_split_MAE=float(group.MAE.max()),maximum_split_RMSE=float(group.RMSE.max()),worst_individual_error=float(group.MaxAE.max()));summaries.append(row)
    summary=pd.DataFrame(summaries);summary.to_csv(dest/'TRAIN_TEST_METRICS.csv',index=False)
    raw=frame[~frame.scaled].drop(columns='scaled');scaled=frame[frame.scaled].drop(columns='scaled');pairs=scaled.merge(raw,on=['dataset','level','split','partition'],suffixes=('_scaled','_raw'),validate='one_to_one')
    for name in ['MAE','RMSE','R2','MaxAE']:pairs['difference_'+name]=pairs[name+'_scaled']-pairs[name+'_raw']
    pairs.to_csv(dest/'PAIRED_SCALING_DIFFERENCES.csv',index=False)
    final=dict(passed=True,scientific_protocol_sha256=p['scientific_protocol_sha256'],final_scaled_members=6000,scaled_ensembles=300,levels=[0,4],outer_splits=150,
        all_outcomes_retained=True,comparison_rows=len(frame),summary_groups=len(summary),native_fits_during_verification=0,
        current_raw_baselines_replayed=True,descriptor_only_deployment_verified=True,automatic_adoption=False,
        archives_sha256={r['archive']:r['archive_sha256'] for r in receipts},completed_UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    c.atomic_json(dest/'FINAL_VERIFIED.json',final);print(summary.to_string(index=False),flush=True);print(json.dumps(final),flush=True)
if __name__=='__main__':main()
