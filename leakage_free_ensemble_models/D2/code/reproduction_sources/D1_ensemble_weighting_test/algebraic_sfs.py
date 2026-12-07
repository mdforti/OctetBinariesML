"""Algebraically equivalent ten-fold KRR scoring for the original SFS search.

No kernel, CV, feature search, fitting partition or selection rule changes.
The original direct scorer verifies all best-path scores after every search.
"""
from __future__ import annotations
import hashlib
import time
from unittest.mock import patch
import numpy as np
from scipy.linalg.lapack import dposv,dpotrf,dpotri
import fast_sfs

OriginalScore=fast_sfs.ExplicitKRRScore


def _solve_positive(matrix,rhs):
    _,solution,info=dposv(np.array(matrix,order='F'),np.asarray(rhs).reshape(len(matrix),-1),
        lower=0,overwrite_a=1,overwrite_b=0)
    if info:raise np.linalg.LinAlgError('Cholesky solve failed: '+str(info))
    return solution.ravel()


def inverse_kernel(X):
    X=np.asarray(X,float)
    if X.ndim!=2 or X.shape[1]<1 or not np.isfinite(X).all():
        raise ValueError('Finite nonempty original descriptors required')
    kernel=X@X.T;kernel*=1/X.shape[1];kernel+=1.;kernel**=3
    kernel.flat[::len(X)+1]+=1.
    factor,info=dpotrf(np.array(kernel,order='F'),lower=0,overwrite_a=1)
    if info:raise np.linalg.LinAlgError('Kernel Cholesky failed: '+str(info))
    upper,info=dpotri(factor,lower=0,overwrite_c=1)
    if info:raise np.linalg.LinAlgError('Kernel inverse failed: '+str(info))
    result=np.triu(upper)+np.triu(upper,1).T
    if not np.isfinite(result).all():raise np.linalg.LinAlgError('Nonfinite kernel inverse')
    return result


def heldout_prediction(inverse,y,train,held):
    # Held-out target values are deliberately never accessed here.
    return _solve_positive(inverse[np.ix_(held,held)],-(inverse[np.ix_(held,train)]@np.asarray(y)[train]))


class AlgebraicScore(OriginalScore):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.direct_fallbacks=0

    def scores(self,X,y):
        X=np.asarray(X,float);y=np.asarray(y,float)
        if self.points!=[fast_sfs.DEFAULT_POINT]:raise ValueError('Only the original default SFS scorer is supported')
        digest=hashlib.blake2b(digest_size=20);digest.update(X.tobytes());digest.update(y.tobytes())
        key=(X.shape,y.shape,digest.digest())
        if self.cache and key in self._cache:
            self.cache_hits+=1;return self._cache[key].copy()
        self.evaluations+=1
        try:
            inverse=inverse_kernel(X)
            losses=[np.mean((heldout_prediction(inverse,y,train,held)-y[held])**2) for train,held in self.folds]
            result=-np.asarray(losses)[None,:]
            if not np.isfinite(result).all():raise np.linalg.LinAlgError('Nonfinite algebraic CV score')
        except np.linalg.LinAlgError:
            self.direct_fallbacks+=1
            result=OriginalScore(self.folds,self.points,cache=False).scores(X,y)
        if self.cache:self._cache[key]=result.copy()
        return result


def select_features(X,y,config):
    started=time.perf_counter()
    if config.selection_jobs!=1:
        raise ValueError('Use one SFS worker per process; parallelize independent members')
    instances=[]
    def factory(*args,**kwargs):
        scorer=AlgebraicScore(*args,**kwargs);instances.append(scorer);return scorer
    try:
        with patch.object(fast_sfs,'ExplicitKRRScore',factory):
            result=fast_sfs.select_features(X,y,config)
        assert len(instances)==1
        scorer=instances[0]
        reference=OriginalScore(scorer.folds,[fast_sfs.DEFAULT_POINT],cache=False)
        records=result['best_subset_at_each_size']
        native=np.array([-reference.scores(X.loc[:,r['features']],y)[0].mean() for r in records])
        accelerated=np.array([r['cv_mse'] for r in records])
        close=np.allclose(native,accelerated,rtol=1e-8,atol=1e-10)
        native_best=records[int(np.argmin(native))]['features']
        same_count_choice=native_best==result['features']
        diagnostic={'kind':'algebraic original ten-fold default-polynomial CV',
            'internal_folds':config.sfs_folds,'best_path_checked_with_original_direct_scorer':True,
            'direct_best_path_scores_close':bool(close),'direct_best_count_choice_matches':bool(same_count_choice),
            'maximum_best_path_CV_MSE_difference':float(np.max(abs(native-accelerated))),
            'individual_candidate_direct_fallbacks':scorer.direct_fallbacks,
            'full_search_direct_fallback':not (close and same_count_choice),
            'kernel_CV_and_search_rules_changed':False}
        if not (close and same_count_choice):
            result=fast_sfs.select_features(X,y,config)
        result['execution']['algebraic_CV_verification']=diagnostic
        result['execution']['seconds_including_direct_verification']=time.perf_counter()-started
        return result
    finally:
        # Do not retain a full subset-score cache across SFS nodes/members.
        for scorer in instances:scorer._cache.clear()
        instances.clear()
