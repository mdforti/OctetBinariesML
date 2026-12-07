"""Exact KRR CV criterion with sklearn's solver and mlxtend's SFS search.

Avoid estimator cloning/validation for every fold of every candidate subset.
This changes execution only; the folds, kernels, ridge solves, squared loss
and floating search remain explicit. Numeric equivalence must be checked
against the original selector before new experiments rely on this path.
"""
from __future__ import annotations
from dataclasses import asdict
import hashlib
import time
import numpy as np
from sklearn.base import BaseEstimator
from sklearn.model_selection import KFold,RepeatedKFold
from sklearn.linear_model._ridge import _solve_cholesky_kernel
from mlxtend.feature_selection import SequentialFeatureSelector
from threadpoolctl import threadpool_limits
from joblib import parallel_config


DEFAULT_POINT={'kernel':'poly','alpha':1.,'gamma':None,'degree':3,'coef0':1.}


class NoFit(BaseEstimator):
    def fit(self,X,y):
        return self


class ExplicitKRRScore:
    def __init__(self,folds,points,cache=True):
        self.folds=folds; self.points=points; self.calls=0
        self.cache=cache; self._cache={}; self.cache_hits=0; self.evaluations=0

    def scores(self,X,y):
        X=np.asarray(X,dtype=float); y=np.asarray(y,dtype=float)
        key=None
        if self.cache:
            digest=hashlib.blake2b(digest_size=20)
            digest.update(X.tobytes()); digest.update(y.tobytes())
            key=(X.shape,y.shape,digest.digest())
            if key in self._cache:
                self.cache_hits+=1
                return self._cache[key].copy()
        self.evaluations+=1
        values=[]
        for point in self.points:
            losses=[]
            gamma=point.get('gamma')
            if gamma is None: gamma=1/X.shape[1]
            for train,validation in self.folds:
                fit=X[train]; test=X[validation]
                if point['kernel']=='poly':
                    kernel=fit@fit.T; kernel*=gamma; kernel+=point.get('coef0',1.)
                    kernel **=point.get('degree',3)
                    cross=test@fit.T; cross*=gamma; cross+=point.get('coef0',1.)
                    cross **=point.get('degree',3)
                elif point['kernel']=='rbf':
                    def gaussian(a,b):
                        distance=np.maximum(np.sum(a*a,axis=1)[:,None]+np.sum(b*b,axis=1)[None,:]-2*a@b.T,0)
                        return np.exp(-gamma*distance)
                    kernel=gaussian(fit,fit); np.fill_diagonal(kernel,1.)
                    cross=gaussian(test,fit)
                else: raise ValueError('Only the existing polynomial/RBF KRR kernels are supported')
                dual=_solve_cholesky_kernel(kernel,y[train,None],np.asarray([point.get('alpha',1.)]),copy=False)
                prediction=(cross@dual).ravel()
                losses.append(np.mean((prediction-y[validation])**2))
            values.append(-np.asarray(losses))
        result=np.asarray(values)
        if self.cache: self._cache[key]=result.copy()
        return result

    def __call__(self,unused_estimator,X,y):
        self.calls+=1
        return float(self.scores(X,y).mean(axis=1).max())


def select_features(X,y,config,repeats=1,forward=True,points=None,floating=True,cache=True):
    from shared_sfs import training_inputs
    X=training_inputs(X,y,config)
    folds=list((KFold(config.sfs_folds,shuffle=True,random_state=config.seed)
        if repeats==1 else RepeatedKFold(n_splits=config.sfs_folds,n_repeats=repeats,random_state=config.seed)).split(X))
    scorer=ExplicitKRRScore(folds,[DEFAULT_POINT] if points is None else points,cache=cache)
    selector=SequentialFeatureSelector(NoFit(),k_features='best',forward=forward,floating=floating,
        scoring=scorer,cv=0,n_jobs=config.selection_jobs,verbose=0)
    start=time.perf_counter()
    with threadpool_limits(1),parallel_config(backend='loky',inner_max_num_threads=1):
        selector.fit(X,y)
    return {'features':list(selector.k_feature_names_),'sfs_cv_mse':float(-selector.k_score_),
        'fit_compounds':X.index.tolist(),'candidate_features':X.columns.tolist(),'config':asdict(config),
        'sfs_folds':[{'fit_compounds':X.iloc[t].index.tolist(),
                      'validation_compounds':X.iloc[v].index.tolist()} for t,v in folds],
        'best_subset_at_each_size':[{'n_features':int(size),'features':list(record['feature_names']),
                                    'cv_mse':float(-record['avg_score'])} for size,record in sorted(selector.subsets_.items())],
        'execution':{'kind':'explicit same KRR solves; mlxtend floating search',
                     'candidate_workers':config.selection_jobs,
                     'seconds':time.perf_counter()-start,
                     'subset_evaluations':scorer.calls if config.selection_jobs==1 else None,
                     'unique_subset_evaluations':scorer.evaluations if config.selection_jobs==1 else None,
                     'cache_hits':scorer.cache_hits if config.selection_jobs==1 else None,
                     'memoizes_identical_X_and_y_only':cache},
        'criterion':{'repeats':repeats,'forward':forward,'floating':floating,
                     'kernel_grid':[DEFAULT_POINT] if points is None else points,
                     'point_rule':'minimum CV MSE over prescribed points for each candidate subset'}}
