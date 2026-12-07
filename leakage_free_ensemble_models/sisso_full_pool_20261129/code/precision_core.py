import numpy as np
ERROR_FLOOR_EV2=1e-6

def scale_from_validation(truth,prediction,score,error_floor_squared=ERROR_FLOOR_EV2):
    truth=np.asarray(truth,dtype=float);prediction=np.asarray(prediction,dtype=float);score=np.asarray(score,dtype=float)
    if truth.ndim!=1 or truth.shape!=prediction.shape or truth.shape!=score.shape or len(truth)<2:raise ValueError('Aligned validation vectors required')
    if not np.isfinite(truth).all() or not np.isfinite(prediction).all() or not np.isfinite(score).all() or not (score>0).all():raise ValueError('Invalid validation values')
    if not np.isfinite(error_floor_squared) or error_floor_squared<=0:raise ValueError('Positive declared squared error floor required')
    scale=float(np.mean(((prediction-truth)**2+error_floor_squared)/score))
    if not np.isfinite(scale) or scale<=0:raise ArithmeticError('Invalid calibration scale')
    return scale

def combine(predictions,calibrated_scores):
    predictions=np.asarray(predictions,dtype=float);calibrated_scores=np.asarray(calibrated_scores,dtype=float)
    if predictions.ndim!=2 or predictions.shape!=calibrated_scores.shape:raise ValueError('Aligned compound-by-member arrays required')
    if not np.isfinite(predictions).all() or not np.isfinite(calibrated_scores).all() or not (calibrated_scores>0).all():raise ValueError('Finite predictions and positive risks required')
    weights=1/calibrated_scores;weights/=weights.sum(axis=1,keepdims=True)
    if not np.isfinite(weights).all() or not (weights>0).all():raise ArithmeticError('Invalid normalized precision weights')
    prediction=np.sum(predictions*weights,axis=1)
    return prediction,weights

