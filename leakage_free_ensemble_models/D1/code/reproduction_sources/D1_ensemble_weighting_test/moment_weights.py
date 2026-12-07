"""Data-estimated error-moment shrinkage for convex KRR combination weights."""
from __future__ import annotations
import numpy as np
from sklearn.covariance import LedoitWolf
from scipy.optimize import minimize


def fit_moment_weights(matrix, targets):
    predictions=np.asarray(matrix,dtype=float); y=np.asarray(targets,dtype=float)
    if (predictions.ndim!=2 or y.ndim!=1 or len(predictions)!=len(y) or len(y)<3
            or predictions.shape[1]<1 or not np.isfinite(predictions).all() or not np.isfinite(y).all()):
        raise ValueError('Finite aligned training OOF predictions and targets required')
    errors=predictions-y[:,None]
    # Uncentered second moments, not centered covariance: bias contributes to MSE.
    estimator=LedoitWolf(assume_centered=True).fit(errors)
    moment=estimator.covariance_
    count=predictions.shape[1]; uniform=np.full(count,1/count)
    scale=max(float(np.trace(moment)/count),np.finfo(float).eps)
    normalized=moment/scale
    solved=minimize(lambda w:float(w@normalized@w),uniform,
        jac=lambda w:2*normalized@w,method='SLSQP',bounds=[(0.,1.)]*count,
        constraints=[{'type':'eq','fun':lambda w:float(w.sum()-1), 'jac':lambda w:np.ones(count)}],
        options={'ftol':1e-12,'maxiter':2000})
    if not solved.success or not np.isfinite(solved.x).all() or solved.x.min() < -1e-9:
        raise RuntimeError('Error-moment weighting optimization failed: '+str(solved.message))
    weights=np.maximum(solved.x,0); weights/=weights.sum()
    gradient=2*normalized@weights
    gap=float(gradient@weights-gradient.min())
    if gap>1e-5 or float(weights@moment@weights)>float(uniform@moment@uniform)+1e-8*scale:
        raise RuntimeError('Error-moment weighting optimality check failed')
    return weights,{'method':'cross_fitted_shrunken_error_second_moment_convex_weights',
        'weights':weights.tolist(),'constraints':'weights>=0; sum(weights)=1',
        'shrinkage_estimator':'LedoitWolf(assume_centered=True)',
        'data_estimated_shrinkage':float(estimator.shrinkage_),
        'shrunken_error_second_moment':moment.tolist(),
        'effective_members':float(1/(weights@weights)),
        'scaled_optimality_gap':gap,'optimizer_success':bool(solved.success),
        'OOF_fit_MSE_eV2':float(np.mean((predictions@weights-y)**2)),
        'uniform_OOF_MSE_eV2':float(np.mean((predictions.mean(axis=1)-y)**2)),
        'scope':'Training-only regularized weight fitting; shrinkage is estimated from OOF error moments, not fixed by hand or chosen from outer test scores'}
