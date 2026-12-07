"""Fold-fitted preprocessing in the original member65 floating-SFS criterion.

Execution caches column-wise preprocessing within each SFS fold. Search,scorer,
folds and loss are verified against native sklearn Pipeline/mlxtend SFS.
"""
from dataclasses import asdict
import hashlib,time,traceback
import numpy as np
from mlxtend.feature_selection import SequentialFeatureSelector
from sklearn.base import BaseEstimator
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model._ridge import _solve_cholesky_kernel
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

DEFAULT_POINT=dict(kernel='poly',alpha=1.,gamma=None,degree=3,coef0=1.)


class NoFit(BaseEstimator):
    def fit(self,X,y):return self


def folds_for(X):return list(KFold(10,shuffle=True,random_state=42).split(X))


class FoldScaledScore:
    def __init__(self,X,y,make_predictor):
        self.raw=X.to_numpy(dtype=float);self.y=y.to_numpy(dtype=float)
        self.make_predictor=make_predictor
        self.lookup={self.raw[:,i].tobytes():i for i in range(self.raw.shape[1])}
        self.folds=folds_for(X);self.transformed=[];self.statistics=[]
        self.calls=0;self.evaluations=0;self.cache_hits=0;self.cache={}
        for a,c in self.folds:
            assert len(a) in (58,59) and len(c) in (6,7)
            prep=make_predictor(DEFAULT_POINT,scale=True)[:-1]
            # mlxtend extracts a NumPy subset and sklearn indexes its fold
            # rows into C-order arrays. Match that storage order exactly;
            # DataFrame/F-order reductions differ at floating-point ties.
            A=prep.fit_transform(self.raw[a],self.y[a]);B=prep.transform(self.raw[c])
            scaler=prep.named_steps['scale'];imputer=prep.named_steps['imputer']
            np.testing.assert_array_equal(imputer.transform(self.raw[a]),self.raw[a])
            assert int(scaler.n_samples_seen_)==len(a)
            np.testing.assert_allclose(scaler.mean_,self.raw[a].mean(axis=0),rtol=1e-12,atol=1e-13)
            np.testing.assert_allclose(scaler.var_,self.raw[a].var(axis=0),rtol=1e-12,atol=1e-13)
            self.transformed.append((A,B))
            self.statistics.append(dict(fit_compounds=X.iloc[a].index.tolist(),validation_compounds=X.iloc[c].index.tolist(),
                samples=len(a),mean=scaler.mean_.tolist(),var=scaler.var_.tolist(),scale=scaler.scale_.tolist(),
                median=imputer.statistics_.tolist()))

    def scores(self,X,y):
        X=np.asarray(X,dtype=float)
        np.testing.assert_array_equal(y,self.y)
        indices=tuple(self.lookup[X[:,i].tobytes()] for i in range(X.shape[1]))
        if indices in self.cache:
            self.cache_hits+=1;return self.cache[indices].copy()
        losses=[];gamma=1/len(indices)
        for (a,c),(A,B) in zip(self.folds,self.transformed):
            if len(indices)==1:
                # A one-column array has a contiguous reduction axis. Match
                # sklearn's scalar-column summation rather than the multi-
                # column cache's strided-axis reduction at numerical ties.
                subset=self.raw[:,indices]
                prep=self.make_predictor(DEFAULT_POINT,scale=True)[:-1]
                fit=prep.fit_transform(subset[a],self.y[a]);validation=prep.transform(subset[c])
            else:
                fit=np.ascontiguousarray(A[:,indices]);validation=np.ascontiguousarray(B[:,indices])
            K=fit@fit.T;K*=gamma;K+=1.;K**=3
            cross=validation@fit.T;cross*=gamma;cross+=1.;cross**=3
            dual=_solve_cholesky_kernel(K,self.y[a,None],np.asarray([1.]),copy=False).ravel()
            losses.append(float(np.mean((cross@dual-self.y[c])**2)))
        values=-np.asarray(losses)
        assert np.isfinite(values).all()
        self.cache[indices]=values.copy();self.evaluations+=1
        return values

    def __call__(self,unused,X,y):
        self.calls+=1;return float(self.scores(X,y).mean())


def extract(selector,X,config):
    return dict(features=list(selector.k_feature_names_),sfs_cv_mse=float(-selector.k_score_),
        fit_compounds=X.index.tolist(),candidate_features=X.columns.tolist(),config=asdict(config),
        sfs_folds=[dict(fit_compounds=X.iloc[a].index.tolist(),validation_compounds=X.iloc[c].index.tolist()) for a,c in folds_for(X)],
        best_subset_at_each_size=[dict(n_features=int(k),features=list(v['feature_names']),cv_mse=float(-v['avg_score']))
            for k,v in sorted(selector.subsets_.items())],
        criterion=dict(repeats=1,forward=True,floating=True,kernel_grid=[DEFAULT_POINT],preprocessing='Median imputer + StandardScaler fitted separately within each SFS fold'))


def fast_selection(X,y,config,make_predictor):
    assert X.shape[0]==65 and X.shape[1] in (24,72) and X.index.equals(y.index) and np.isfinite(X.to_numpy()).all()
    start=time.monotonic();score=FoldScaledScore(X,y,make_predictor)
    selector=SequentialFeatureSelector(NoFit(),k_features='best',forward=True,floating=True,scoring=score,cv=0,n_jobs=1,verbose=0)
    with threadpool_limits(1):selector.fit(X,y)
    result=extract(selector,X,config)
    result['SFS_fold_preprocessing']=score.statistics
    result['execution']=dict(kind='Fold-wise native preprocessing cached across subsets;native Cholesky;original mlxtend floating search',
        seconds=time.monotonic()-start,calls=score.calls,unique_subset_evaluations=score.evaluations,cache_hits=score.cache_hits)
    return result


def native_selection(X,y,config,make_predictor):
    start=time.monotonic()
    selector=SequentialFeatureSelector(make_predictor(DEFAULT_POINT,scale=True),k_features='best',forward=True,floating=True,
        scoring='neg_mean_squared_error',cv=folds_for(X),n_jobs=1,verbose=0)
    with threadpool_limits(1):selector.fit(X,y)
    result=extract(selector,X,config)
    result['execution']=dict(kind='Full native Pipeline + mlxtend floating SFS',seconds=time.monotonic()-start)
    return result


def verify_path(selection,X,y,make_predictor,check_every_size=True):
    assert selection['fit_compounds']==X.index.tolist() and selection['candidate_features']==X.columns.tolist()
    path=selection['best_subset_at_each_size']
    assert [v['n_features'] for v in path]==list(range(1,X.shape[1]+1))
    assert selection['features']==path[int(np.argmin([v['cv_mse'] for v in path]))]['features']
    records=[];largest=0.0
    values=X.to_numpy(dtype=float);targets=y.to_numpy(dtype=float)
    for step in path if check_every_size else [next(v for v in path if v['features']==selection['features'])]:
        names=step['features'];assert len(names)==step['n_features'] and len(names)==len(set(names))
        subset=values[:,[X.columns.get_loc(v) for v in names]]
        losses=[]
        for a,c in folds_for(X):
            native=make_predictor(DEFAULT_POINT,scale=True).fit(subset[a],targets[a])
            losses.append(float(np.mean((native.predict(subset[c])-targets[c])**2)))
        mean=float(np.mean(losses));largest=max(largest,abs(mean-step['cv_mse']))
        np.testing.assert_allclose(mean,step['cv_mse'],rtol=1e-8,atol=1e-10)
        records.append(dict(n_features=len(names),native_fold_MSE=losses,maximum_mean_difference=abs(mean-step['cv_mse'])))
    return dict(passed=True,native_path_fold_predictions=len(records)*10,maximum_mean_CV_difference=largest,steps=records)


def select_features(X,y,config,make_predictor):
    """Only the65 fitting inputs/targets enter this API. Native fallback is explicit."""
    with threadpool_limits(1):
        selected=fast_selection(X,y,config,make_predictor)
        fast_execution=selected['execution'].copy();fallback_error=None
        try:
            proof=verify_path(selected,X,y,make_predictor)
        except AssertionError:
            fallback_error=traceback.format_exc()
            selected=native_selection(X,y,config,make_predictor)
            proof=verify_path(selected,X,y,make_predictor)
        selected['verification']=proof
        selected['execution'].update(primary_fast_execution=fast_execution,native_full_search_fallback=fallback_error is not None,
            native_fallback_cause=fallback_error)
        return selected


def full_native_comparison(selected,X,y,config,make_predictor,reference=None):
    if reference is None:reference=native_selection(X,y,config,make_predictor)
    assert selected['features']==reference['features']
    assert [v['features'] for v in selected['best_subset_at_each_size']]==[v['features'] for v in reference['best_subset_at_each_size']]
    expected=np.asarray([v['cv_mse'] for v in reference['best_subset_at_each_size']])
    actual=np.asarray([v['cv_mse'] for v in selected['best_subset_at_each_size']])
    np.testing.assert_allclose(actual,expected,rtol=1e-8,atol=1e-10)
    return dict(passed=True,all_best_subset_feature_lists_exactly_match=True,chosen_feature_list_exactly_matches=True,
        maximum_path_CV_MSE_difference=float(np.max(abs(actual-expected))),native_search_seconds=reference['execution']['seconds'])
