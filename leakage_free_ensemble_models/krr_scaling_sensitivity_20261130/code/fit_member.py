"""One fit-only scaled SFS -> fixed-feature KRR tuning -> own-validation calibration."""
import argparse,json,resource,time
import numpy as np
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import GridSearchCV,ParameterGrid,ShuffleSplit
from sklearn.preprocessing import StandardScaler
from mlxtend.feature_selection import SequentialFeatureSelector
from threadpoolctl import threadpool_limits
import common as c
import scaled_sfs as fs
import core


def fold_preprocessing(T,y):
    records=[]
    for number,(a,b) in enumerate(ShuffleSplit(10,test_size=.2,random_state=42).split(T)):
        prep=c.make_predictor({},scale=True)[:-1];prep.fit(T.iloc[a],y.iloc[a]);z=prep.named_steps['scale'];i=prep.named_steps['imputer']
        assert len(a)==52 and len(b)==13 and int(z.n_samples_seen_)==52
        records.append(dict(fold=number,fit_compounds=T.iloc[a].index.tolist(),validation_compounds=T.iloc[b].index.tolist(),
            n_samples_seen=52,mean=z.mean_.tolist(),var=z.var_.tolist(),scale=z.scale_.tolist(),median=i.statistics_.tolist()))
    return records

def fit_one(inp,p,scaled=True,native_reference=False):
    begin=time.perf_counter();X,y,V,v,Q=c.frames(inp,p);cfg=c.SFSConfig(inp['level'])
    with threadpool_limits(1):
        if scaled:
            selected=fs.select_features(X,y,cfg,c.make_predictor)
            reference=fs.full_native_comparison(selected,X,y,cfg,c.make_predictor) if native_reference else None
        else:
            selector=SequentialFeatureSelector(KernelRidge(kernel='poly'),k_features='best',forward=True,floating=True,
                scoring='neg_mean_squared_error',cv=fs.folds_for(X),n_jobs=1,verbose=0).fit(X,y)
            selected=fs.extract(selector,X,cfg);reference=None
        names=selected['features'];T=X.loc[:,names]
        if scaled:
            grid=[{'krr__'+k:v for k,v in point.items()} for point in p['tuning']['grid']]
            search=GridSearchCV(c.make_predictor({},scale=True),grid,scoring='neg_mean_squared_error',
                cv=ShuffleSplit(10,test_size=.2,random_state=42),n_jobs=1,error_score='raise').fit(T,y)
            params={k.removeprefix('krr__'):v for k,v in search.best_params_.items()}
        else:
            search=GridSearchCV(KernelRidge(),p['tuning']['grid'],scoring='neg_mean_squared_error',
                cv=ShuffleSplit(10,test_size=.2,random_state=42),n_jobs=1,error_score='raise').fit(T.to_numpy(),y.to_numpy())
            params=search.best_params_
        candidates=list(ParameterGrid(p['tuning']['grid']));assert len(candidates)==33
        chosen=int(search.best_index_);assert candidates[chosen]==params
        cv=np.array([-search.cv_results_[f'split{i}_test_score'] for i in range(10)]).T.copy(order='C')
        assert chosen==int(np.argmin(cv.mean(axis=1))) and cv.shape==(33,10) and np.isfinite(cv).all()
        model=c.make_predictor(params,scale=scaled).fit(T,y)
        median=model.named_steps['imputer'].statistics_;A=model.named_steps['krr'].X_fit_
        if scaled:
            z=model.named_steps['scale'];assert isinstance(z,StandardScaler) and int(z.n_samples_seen_)==65
            np.testing.assert_allclose(z.mean_,T.to_numpy().mean(axis=0),rtol=1e-12,atol=1e-13)
            np.testing.assert_allclose(z.var_,T.to_numpy().var(axis=0),rtol=1e-12,atol=1e-13)
            scaler=dict(enabled=True,n_samples_seen=65,mean=z.mean_.tolist(),var=z.var_.tolist(),scale=z.scale_.tolist())
            folds=fold_preprocessing(T,y)
        else:scaler=dict(enabled=False);folds=[]
        np.testing.assert_array_equal(median,np.median(T.to_numpy(),axis=0))
        runtime=core.prepare_member(model,names)
        calibration=core.calibrate_member(runtime,V,v,X.index.tolist())
        prediction,score=core.member_prediction_and_score(runtime,Q)
        value=dict(dataset='D1',level=inp['level'],split=inp['split'],member=inp['member'],scaled=scaled,
            scientific_protocol_sha256=p['scientific_protocol_sha256'],input_signature=inp['input_signature'],feature_pool=inp['features'],
            fit_compounds=X.index.tolist(),validation_compounds=V.index.tolist(),features=names,
            selected_indices=[X.columns.get_loc(n) for n in names],params=params,candidate=chosen,cv_mse=cv.tolist(),
            median=median.tolist(),scaler=scaler,X_fit=A.tolist(),fit_matrix_order='F' if A.flags.f_contiguous and not A.flags.c_contiguous else 'C',
            dual=model.named_steps['krr'].dual_coef_.tolist(),calibration_scale=calibration['calibration_scale'],prediction=prediction.tolist(),score=score.tolist(),
            sfs=selected,native_reference=reference,tuning_fold_preprocessing=folds,
            outer_test_targets_loaded=False,fixed70_30_used=False,elapsed_seconds=time.perf_counter()-begin,
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if scaled:c.validate_result(value,inp)
        return value

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',required=True);parser.add_argument('--output',required=True);a=parser.parse_args()
    p=c.verify_execution();inp=json.loads(open(a.input).read());value=fit_one(inp,p);c.atomic_json(a.output,value)
    print(json.dumps(dict(level=value['level'],split=value['split'],member=value['member'],features=len(value['features']),seconds=value['elapsed_seconds'],passed=True)),flush=True)
if __name__=='__main__':main()
